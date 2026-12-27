"""Football (soccer) analysis pipeline: BoT-SORT+GMC, LAB K-Means team clustering, ball proximity proxy."""
from __future__ import annotations

import gc
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.tracker import resolve_yolo_weights, write_botsort_yaml
from core.video import VideoEncoder, compute_hist, crop_img, is_scene_cut
from db import DATA, clear_video_results, q, save_summary, set_job

COCO_PERSON = 0
COCO_BALL = 32


def extract_torso_lab(bgr: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray | None:
    """Extract median CIELAB color of upper-torso jersey pixels (excluding grass green & dark edges)."""
    h, w = bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 22:
        return None
    tx1 = max(0, int(x1 + bw * 0.22))
    tx2 = min(w, int(x2 - bw * 0.22))
    ty1 = max(0, int(y1 + bh * 0.16))
    ty2 = min(h, int(y1 + bh * 0.50))
    crop = bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Exclude green grass pixels leaking into torso box
    grass = (hsv[..., 0] >= 32) & (hsv[..., 0] <= 88) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 35)
    valid = ~grass
    if int(valid.sum()) < 8:
        valid = np.ones(crop.shape[:2], dtype=bool)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    return np.median(lab[valid], axis=0).astype(np.float32)


def cluster_teams_lab(samples_by_tid: dict[int, list[np.ndarray]]) -> tuple[dict[int, tuple[str, float, str]], dict[str, str]]:
    """
    Cluster player tracks into Team A, Team B, and Outlier/Official using K-Means (k=2)
    on median CIELAB jersey colors. Returns (tid -> (team, conf, role), team_hex_colors).
    """
    tids = [t for t, arrs in samples_by_tid.items() if len(arrs) >= 2]
    if len(tids) < 4:
        return {t: ("unknown", 0.0, "player") for t in samples_by_tid}, {"team_a": "#f8fafc", "team_b": "#334155"}

    feats = np.stack([np.median(np.stack(samples_by_tid[t], axis=0), axis=0) for t in tids], axis=0).astype(np.float32)
    # Emphasize lightness (L) alongside a/b so white vs dark kits separate cleanly
    weights = np.array([1.2, 1.0, 1.0], dtype=np.float32)
    wf = feats * weights

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    _, labels, centers = cv2.kmeans(wf, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(-1)

    # Order deterministically: brighter cluster -> Team A, darker cluster -> Team B
    if centers[0, 0] >= centers[1, 0]:
        map_lbl = {0: "team_a", 1: "team_b"}
        c_a, c_b = centers[0] / weights, centers[1] / weights
    else:
        map_lbl = {1: "team_a", 0: "team_b"}
        c_a, c_b = centers[1] / weights, centers[0] / weights

    def _lab_to_hex(lab_vec: np.ndarray) -> str:
        u8 = np.clip(lab_vec, 0, 255).astype(np.uint8).reshape(1, 1, 3)
        bgr = cv2.cvtColor(u8, cv2.COLOR_LAB2BGR)[0, 0]
        return f"#{int(bgr[2]):02x}{int(bgr[1]):02x}{int(bgr[0]):02x}"

    hex_colors = {"team_a": _lab_to_hex(c_a), "team_b": _lab_to_hex(c_b)}
    sep = float(np.linalg.norm((c_a - c_b) * weights))

    out: dict[int, tuple[str, float, str]] = {}
    for tid, feat, lbl in zip(tids, wf, labels):
        d0 = float(np.linalg.norm(feat - c_a * weights))
        d1 = float(np.linalg.norm(feat - c_b * weights))
        d_min, d_max = min(d0, d1), max(d0, d1)
        margin = (d_max - d_min) / max(d_max + d_min, 1e-6)
        conf = round(float(min(0.99, max(0.35, 0.5 + margin * 0.5))), 3)
        team = map_lbl[int(lbl)]
        # Flag extreme color outliers (e.g., yellow/cyan GK or referee far from both kit centroids)
        role = "official_or_gk" if (sep > 25.0 and d_min > max(42.0, sep * 0.65)) else "player"
        if role == "official_or_gk":
            team = "official_gk"
        out[tid] = (team, conf, role)

    for tid in samples_by_tid:
        if tid not in out:
            out[tid] = ("unknown", 0.0, "player")
    return out, hex_colors


def _pitch_mask_ratio(bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(cv2.resize(bgr, (320, 180)), cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 88) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 35)
    return float(green.mean())


def run_football_analysis(vid: str, imgsz: int, job_lock):
    """Run full Football pipeline: BoT-SORT+GMC tracking, LAB team clustering, ball tracking, proximity proxy."""
    model = None
    with job_lock:
        try:
            import torch
            from ultralytics import YOLO

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            dev_name = "CPU" if dev == "cpu" else torch.cuda.get_device_name(0)
            v = q("SELECT * FROM videos WHERE id=?", (vid,))[0]
            fps = float(v["fps"] or 25.0)
            fw, fh = int(v["width"]), int(v["height"])
            total_frames = max(1, int(v["frames"] or 1))

            q("UPDATE videos SET status='processing', progress=0, error=NULL, device=? WHERE id=?", (dev_name, vid))
            set_job(vid, "running", 0.02, stage="Loading YOLO11s + BoT-SORT (GMC)")
            clear_video_results(vid)

            model = YOLO(resolve_yolo_weights())
            cap = cv2.VideoCapture(v["path"])

            det_buf: list[tuple] = []
            ball_buf: list[tuple] = []
            events_buf: list[tuple] = []
            best_crops: dict[int, tuple[float, np.ndarray]] = {}
            color_samples: dict[int, list[np.ndarray]] = defaultdict(list)
            track_stats: dict[int, dict[str, Any]] = {}
            ball_positions: dict[int, tuple[float, float, float]] = {}
            player_frame_boxes: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)

            prev_hist = None
            scene_cuts = 0
            pitch_ratios: list[float] = []
            i = 0

            with tempfile.TemporaryDirectory() as td:
                tracker_yaml = str(write_botsort_yaml(fps, Path(td), use_gmc=True))

                # Pass 1: Detect + Track players & sports ball sequentially (RAM-safe)
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_sec = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else (i / fps)

                    # Scene-cut detection (resets ball jump gating, logs cut event)
                    if i % 3 == 0:
                        ch = compute_hist(fr)
                        if is_scene_cut(prev_hist, ch, thresh=0.52):
                            scene_cuts += 1
                            events_buf.append((vid, t_sec, i, "scene_cut", f"Camera cut #{scene_cuts}", "detected", 0.9, json.dumps({})))
                        prev_hist = ch

                    if i % 15 == 0:
                        pitch_ratios.append(_pitch_mask_ratio(fr))

                    r = model.track(
                        fr,
                        persist=True,
                        tracker=tracker_yaml,
                        imgsz=imgsz,
                        device=dev,
                        classes=[COCO_PERSON, COCO_BALL],
                        conf=0.14,
                        iou=0.55,
                        verbose=False,
                    )[0]

                    best_ball = None
                    if r.boxes is not None and len(r.boxes) > 0:
                        xyxy = r.boxes.xyxy.tolist()
                        confs = r.boxes.conf.tolist()
                        clss = r.boxes.cls.int().tolist()
                        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(clss)

                        for (x1, y1, x2, y2), tid, c, k in zip(xyxy, ids, confs, clss):
                            if k == COCO_BALL:
                                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                                # Reject off-pitch false positives (stands/ad boards y<0.30H, sideline/camera area y>0.80H)
                                if not (fh * 0.30 <= cy <= fh * 0.80):
                                    continue
                                if best_ball is None or c > best_ball[2]:
                                    best_ball = (cx, cy, float(c))
                                continue
                            if tid < 0:
                                continue
                            bw, bh = x2 - x1, y2 - y1
                            # Filter out distant tiny stadium spectators above pitch band
                            if bh < 18:
                                continue
                            det_buf.append((vid, i, t_sec, tid, "person", float(c), x1, y1, x2, y2))
                            player_frame_boxes[i].append((tid, x1, y1, x2, y2))

                            st = track_stats.get(tid)
                            if st is None:
                                track_stats[tid] = {
                                    "first_frame": i,
                                    "last_frame": i,
                                    "first_t": t_sec,
                                    "last_t": t_sec,
                                    "n": 1,
                                    "max_conf": float(c),
                                    "sum_conf": float(c),
                                    "max_w": bw,
                                    "max_h": bh,
                                }
                            else:
                                st["last_frame"] = i
                                st["last_t"] = t_sec
                                st["n"] += 1
                                st["max_conf"] = max(st["max_conf"], float(c))
                                st["sum_conf"] += float(c)
                                st["max_w"] = max(st["max_w"], bw)
                                st["max_h"] = max(st["max_h"], bh)

                            # Sample jersey LAB colors periodically (up to 18 samples per track)
                            if i % 6 == 0 and len(color_samples[tid]) < 18:
                                lab_v = extract_torso_lab(fr, x1, y1, x2, y2)
                                if lab_v is not None:
                                    color_samples[tid].append(lab_v)

                            sc = float(c) * bw * bh
                            if tid not in best_crops or sc > best_crops[tid][0]:
                                cr = crop_img(fr, x1, y1, x2, y2)
                                if cr is not None:
                                    best_crops[tid] = (sc, cr)

                    if best_ball is not None:
                        ball_positions[i] = best_ball
                        ball_buf.append((vid, i, t_sec, best_ball[0], best_ball[1], best_ball[2], "yolo11s", 0))

                    i += 1
                    if len(det_buf) >= 300:
                        q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=det_buf)
                        det_buf = []
                    if len(ball_buf) >= 150:
                        q("INSERT INTO ball_tracks VALUES(?,?,?,?,?,?,?,?)", many=ball_buf)
                        ball_buf = []
                    if i % 20 == 0:
                        prog = 0.05 + 0.65 * (i / total_frames)
                        q("UPDATE videos SET progress=? WHERE id=?", (prog, vid))
                        set_job(vid, "running", prog, stage=f"Tracking frame {i}/{total_frames}")

                if det_buf:
                    q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=det_buf)
                if ball_buf:
                    q("INSERT INTO ball_tracks VALUES(?,?,?,?,?,?,?,?)", many=ball_buf)
            cap.release()
            del model
            model = None
            gc.collect()
            torch.cuda.empty_cache()

            # Stage 2: Team classification via CIELAB K-Means
            set_job(vid, "running", 0.72, stage="Clustering team kits (CIELAB K-Means)")
            team_map, team_hex = cluster_teams_lab(color_samples)

            track_rows = []
            for tid, st in track_stats.items():
                team, tconf, role = team_map.get(tid, ("unknown", 0.0, "player"))
                track_rows.append((
                    vid, tid, "person", role, team, tconf,
                    st["first_frame"], st["last_frame"], st["first_t"], st["last_t"],
                    st["n"], st["max_conf"], st["sum_conf"] / max(1, st["n"]), st["max_w"], st["max_h"],
                ))
            if track_rows:
                q("INSERT INTO tracks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", many=track_rows)

            for tid, (_, cr) in best_crops.items():
                cv2.imwrite(str(DATA / "crops" / f"{vid}_{tid}.jpg"), cr)

            # Stage 3: Proximity-based ball control proxy (explicitly labeled as proxy, NOT official Opta possession)
            prox_frames = {"team_a": 0, "team_b": 0, "official_gk": 0, "unknown": 0}
            for fi, (bx, by, _bc) in ball_positions.items():
                players = player_frame_boxes.get(fi, [])
                if not players:
                    continue
                nearest = min(
                    players,
                    key=lambda p: ((p[1] + p[3]) / 2.0 - bx) ** 2 + (p[4] - by) ** 2,
                )
                dist_px = float(np.hypot((nearest[1] + nearest[3]) / 2.0 - bx, nearest[4] - by))
                # Proximity threshold scaled to frame height (~6% of frame height ≈ 2–2.5m on wide tactical view)
                if dist_px <= fh * 0.075:
                    tm = team_map.get(nearest[0], ("unknown", 0.0, "player"))[0]
                    prox_frames[tm] = prox_frames.get(tm, 0) + 1

            total_prox = max(1, prox_frames["team_a"] + prox_frames["team_b"])
            ball_vis_pct = round(100.0 * len(ball_positions) / max(1, i), 1)
            avg_pitch_ratio = round(float(np.mean(pitch_ratios)) if pitch_ratios else 0.0, 3)

            # Stage 4: Render compact browser-playable H.264 annotated video
            set_job(vid, "running", 0.78, stage="Rendering annotated H.264 video")
            palette = {
                "team_a": (245, 245, 245),
                "team_b": (90, 90, 235),
                "official_gk": (0, 215, 255),
                "unknown": (160, 160, 160),
            }
            det_by_frame: dict[int, list[dict]] = defaultdict(list)
            for r in q("SELECT frame, tid, x1, y1, x2, y2 FROM dets WHERE vid=?", (vid,)):
                det_by_frame[r["frame"]].append(r)

            cap = cv2.VideoCapture(v["path"])
            enc = VideoEncoder(DATA / "annotated" / f"{vid}.mp4", fps, fw, fh, max_width=1280)
            fi = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                for d in det_by_frame.get(fi, []):
                    tm = team_map.get(d["tid"], ("unknown", 0.0, "player"))[0]
                    col = palette.get(tm, (160, 160, 160))
                    cv2.rectangle(fr, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), col, 2)
                    cv2.putText(
                        fr,
                        f"#{d['tid']}",
                        (int(d["x1"]), max(12, int(d["y1"]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        col,
                        1,
                    )
                if fi in ball_positions:
                    bx, by, _ = ball_positions[fi]
                    cv2.circle(fr, (int(bx), int(by)), 6, (0, 255, 255), 2)
                enc.write(fr)
                fi += 1
                if fi % 60 == 0:
                    set_job(vid, "running", 0.78 + 0.20 * (fi / max(1, i)), stage="Rendering annotated H.264 video")
            cap.release()
            enc.close()

            if events_buf:
                q("INSERT INTO events(vid, t, frame, kind, label, tier, conf, meta) VALUES(?,?,?,?,?,?,?,?)", many=events_buf)

            summary = {
                "sport": "football",
                "frames_processed": i,
                "scene_cuts": scene_cuts,
                "total_tracks": len(track_stats),
                "team_counts": {
                    "team_a": sum(1 for _, (t, _, _) in team_map.items() if t == "team_a"),
                    "team_b": sum(1 for _, (t, _, _) in team_map.items() if t == "team_b"),
                    "official_gk": sum(1 for _, (t, _, _) in team_map.items() if t == "official_gk"),
                    "unknown": sum(1 for _, (t, _, _) in team_map.items() if t == "unknown"),
                },
                "team_colors": team_hex,
                "ball_frames_detected": len(ball_positions),
                "ball_visibility_pct": ball_vis_pct,
                "proximity_control_proxy": {
                    "available": (prox_frames["team_a"] + prox_frames["team_b"]) >= 15,
                    "team_a_pct": round(100.0 * prox_frames["team_a"] / total_prox, 1),
                    "team_b_pct": round(100.0 * prox_frames["team_b"] / total_prox, 1),
                    "sample_frames": prox_frames["team_a"] + prox_frames["team_b"],
                    "note": "Proximity-based ball control proxy (NOT official Opta possession).",
                },
                "calibration": {
                    "status": "normalized_image_plane",
                    "pitch_grass_ratio": avg_pitch_ratio,
                    "metric_speed_available": False,
                    "reason": "Single-camera broadcast view without verified 32-keypoint metric homography; speeds in km/h and distances in meters are intentionally withheld.",
                },
                "tiers": {
                    "player_tracking": "detected",
                    "team_classification": "estimated",
                    "ball_tracking": "detected",
                    "proximity_control": "derived",
                    "metric_speed_xg": "unavailable",
                },
            }
            save_summary(vid, "football", summary)
            q("UPDATE videos SET status='done', progress=1.0 WHERE id=?", (vid,))
            set_job(vid, "done", 1.0, stage="Complete", meta={"device": dev_name})
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            q("UPDATE videos SET status='failed', error=? WHERE id=?", (err, vid))
            set_job(vid, "failed", 0.0, stage="Failed", error=err)
        finally:
            if model is not None:
                del model
            gc.collect()
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
