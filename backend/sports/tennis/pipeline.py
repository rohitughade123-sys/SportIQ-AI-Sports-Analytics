"""Tennis analysis pipeline: court-zone player tracking, scene-cut detection, yellow ball tracker, bounce detection."""
from __future__ import annotations

import gc
import json
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.tracker import resolve_yolo_weights, write_bytetrack_yaml
from core.video import VideoEncoder, compute_hist, crop_img, is_scene_cut
from db import DATA, clear_video_results, q, save_summary, set_job

COCO_PERSON = 0
COCO_BALL = 32


def is_wide_court_frame(bgr: np.ndarray) -> tuple[bool, float]:
    """Detect wide broadcast/aerial tennis rally view vs close-up/replay cut across grass, blue hard-court, and clay."""
    small = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Grass green, hard-court blue, or clay red/terracotta dominant surface check
    green = (hsv[..., 0] >= 28) & (hsv[..., 0] <= 88) & (hsv[..., 1] >= 30) & (hsv[..., 2] >= 40)
    blue = (hsv[..., 0] >= 90) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 45)
    clay = ((hsv[..., 0] <= 22) | (hsv[..., 0] >= 162)) & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 60)
    court_frac = float(np.maximum(green.mean(), np.maximum(blue.mean(), clay.mean())))
    # Check straight bright white court lines in central band
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bright = ((gray > 185) & (hsv[..., 1] < 65)).astype(np.uint8) * 255
    edges = cv2.Canny(bright, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=40, maxLineGap=10)
    n_lines = 0 if lines is None else len(lines)
    is_wide = (court_frac >= 0.25) and (n_lines >= 4)
    return is_wide, court_frac


def detect_tennis_ball_motion(
    prev_bgr: np.ndarray | None,
    curr_bgr: np.ndarray,
    last_xy: tuple[float, float] | None,
    fw: int,
    fh: int,
) -> tuple[float, float, float] | None:
    """
    Lightweight temporal tennis-ball detector combining optic-yellow HSV mask + frame-difference motion.
    Catches fast motion-blurred tennis balls on grass/hard courts when single-frame YOLO misses them.
    """
    if prev_bgr is None:
        return None
    diff = cv2.absdiff(cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY))
    hsv = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2HSV)
    # Bright optic-yellow/lime ball signature
    yellow = (hsv[..., 0] >= 22) & (hsv[..., 0] <= 46) & (hsv[..., 1] >= 90) & (hsv[..., 2] >= 145)
    moving = diff > 22
    mask = (yellow & moving).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    best = None
    max_jump = 0.22 * float(np.hypot(fw, fh))
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 6 or area > 260:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        ar = max(w, h) / max(1, min(w, h))
        if ar > 2.6:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        # Ignore broadcast scoreboard/logo region at very top corners
        if cy < fh * 0.14 and (cx < fw * 0.28 or cx > fw * 0.72):
            continue
        if last_xy is not None:
            dist = float(np.hypot(cx - last_xy[0], cy - last_xy[1]))
            if dist > max_jump:
                continue
        score = float(min(0.85, 0.35 + (area / 120.0) * 0.35))
        if best is None or score > best[2]:
            best = (cx, cy, score)
    return best


def detect_bounces(
    ball_points: list[tuple[int, float, float, float]],
    fps: float,
    wide_frames: set[int],
) -> list[dict[str, Any]]:
    """
    Detect candidate tennis ball bounces using vertical-velocity sign reversal (downward -> upward)
    inside continuous wide-court segments (no gaps > 5 frames).
    """
    if len(ball_points) < 6:
        return []
    bounces: list[dict[str, Any]] = []
    min_gap = max(8, int(round(fps * 0.35)))
    last_bounce_f = -999

    for idx in range(2, len(ball_points) - 2):
        f_prev, t_prev, _xp, yp = ball_points[idx - 2]
        f_curr, t_curr, xc, yc = ball_points[idx]
        f_next, t_next, _xn, yn = ball_points[idx + 2]
        if f_curr not in wide_frames:
            continue
        if (f_curr - f_prev) > 5 or (f_next - f_curr) > 5:
            continue
        if (f_curr - last_bounce_f) < min_gap:
            continue
        vy_in = (yc - yp) / max(1, f_curr - f_prev)
        vy_out = (yn - yc) / max(1, f_next - f_curr)
        # Image-space downward motion is +y; upward bounce is -y
        if vy_in > 2.0 and vy_out < -1.8:
            bounces.append({
                "frame": int(f_curr),
                "t": float(t_curr),
                "x": round(float(xc), 1),
                "y": round(float(yc), 1),
                "conf": round(float(min(0.90, 0.45 + (abs(vy_in) + abs(vy_out)) / 30.0)), 2),
            })
            last_bounce_f = f_curr
    return bounces


def run_tennis_analysis(vid: str, imgsz: int, job_lock):
    """Run full Tennis pipeline: shot-boundary detection, Near/Far player tracking, hybrid ball tracking, bounce detection."""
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
            set_job(vid, "running", 0.02, stage="Loading YOLO11s + ByteTrack")
            clear_video_results(vid)

            model = YOLO(resolve_yolo_weights())
            cap = cv2.VideoCapture(v["path"])

            det_buf: list[tuple] = []
            ball_buf: list[tuple] = []
            events_buf: list[tuple] = []
            best_crops: dict[int, tuple[float, np.ndarray]] = {}
            track_stats: dict[int, dict[str, Any]] = {}
            track_y_samples: dict[int, list[float]] = defaultdict(list)

            ball_points: list[tuple[int, float, float, float]] = []
            ball_by_frame: dict[int, tuple[float, float, float, str]] = {}
            wide_frames: set[int] = set()
            rally_segments: list[dict[str, Any]] = []
            curr_seg: dict[str, Any] | None = None

            prev_hist = None
            prev_fr = None
            last_ball_xy: tuple[float, float] | None = None
            scene_cuts = 0
            i = 0

            with tempfile.TemporaryDirectory() as td:
                tracker_yaml = str(write_bytetrack_yaml(fps, Path(td)))

                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    t_sec = pos_ms / 1000.0 if pos_ms and pos_ms > 0 else (i / fps)

                    # Scene-cut & wide-court classification
                    ch = compute_hist(fr)
                    cut = is_scene_cut(prev_hist, ch, thresh=0.58)
                    prev_hist = ch
                    if cut:
                        scene_cuts += 1
                        last_ball_xy = None
                        events_buf.append((vid, t_sec, i, "scene_cut", f"Camera cut #{scene_cuts}", "detected", 0.92, json.dumps({})))

                    is_wide, _ = is_wide_court_frame(fr)
                    if is_wide:
                        wide_frames.add(i)
                        if curr_seg is None or cut:
                            if curr_seg is not None:
                                rally_segments.append(curr_seg)
                            curr_seg = {"start_frame": i, "end_frame": i, "start_t": t_sec, "end_t": t_sec}
                        else:
                            curr_seg["end_frame"] = i
                            curr_seg["end_t"] = t_sec
                    else:
                        if curr_seg is not None:
                            rally_segments.append(curr_seg)
                            curr_seg = None

                    if is_wide:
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

                        yolo_ball = None
                        if r.boxes is not None and len(r.boxes) > 0:
                            xyxy = r.boxes.xyxy.tolist()
                            confs = r.boxes.conf.tolist()
                            clss = r.boxes.cls.int().tolist()
                            ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(clss)

                            for (x1, y1, x2, y2), tid, c, k in zip(xyxy, ids, confs, clss):
                                if k == COCO_BALL:
                                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                                    if yolo_ball is None or c > yolo_ball[2]:
                                        yolo_ball = (cx, cy, float(c))
                                    continue
                                if tid < 0:
                                    continue
                                bw, bh = x2 - x1, y2 - y1
                                cx, cy_bot = (x1 + x2) / 2.0, y2
                                # Focus tracking inside court band (exclude side umpire chair & spectators)
                                if cx < fw * 0.10 or cx > fw * 0.86 or cy_bot < fh * 0.22:
                                    continue
                                det_buf.append((vid, i, t_sec, tid, "person", float(c), x1, y1, x2, y2))
                                track_y_samples[tid].append(cy_bot / max(1, fh))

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

                                sc = float(c) * bw * bh
                                if tid not in best_crops or sc > best_crops[tid][0]:
                                    cr = crop_img(fr, x1, y1, x2, y2)
                                    if cr is not None:
                                        best_crops[tid] = (sc, cr)

                        # Hybrid ball detection: YOLO11s first, temporal yellow-ball motion fallback if missed
                        if yolo_ball is not None:
                            bx, by, bc = yolo_ball
                            ball_by_frame[i] = (bx, by, bc, "yolo11s")
                            ball_points.append((i, t_sec, bx, by))
                            ball_buf.append((vid, i, t_sec, bx, by, bc, "yolo11s", 0))
                            last_ball_xy = (bx, by)
                        else:
                            mot = detect_tennis_ball_motion(prev_fr if not cut else None, fr, last_ball_xy, fw, fh)
                            if mot is not None:
                                bx, by, bc = mot
                                ball_by_frame[i] = (bx, by, bc, "hsv_motion")
                                ball_points.append((i, t_sec, bx, by))
                                ball_buf.append((vid, i, t_sec, bx, by, bc, "hsv_motion", 0))
                                last_ball_xy = (bx, by)

                    prev_fr = fr
                    i += 1
                    if len(det_buf) >= 250:
                        q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=det_buf)
                        det_buf = []
                    if len(ball_buf) >= 150:
                        q("INSERT INTO ball_tracks VALUES(?,?,?,?,?,?,?,?)", many=ball_buf)
                        ball_buf = []
                    if i % 20 == 0:
                        prog = 0.05 + 0.68 * (i / total_frames)
                        q("UPDATE videos SET progress=? WHERE id=?", (prog, vid))
                        set_job(vid, "running", prog, stage=f"Analyzing tennis frame {i}/{total_frames}")

                if curr_seg is not None:
                    rally_segments.append(curr_seg)
                if det_buf:
                    q("INSERT INTO dets VALUES(?,?,?,?,?,?,?,?,?,?)", many=det_buf)
                if ball_buf:
                    q("INSERT INTO ball_tracks VALUES(?,?,?,?,?,?,?,?)", many=ball_buf)
            cap.release()
            del model
            model = None
            gc.collect()
            torch.cuda.empty_cache()

            # Role assignment: Near Player (bottom half), Far Player (top court half), Line Judge / Ball Kid
            track_roles: dict[int, tuple[str, str]] = {}
            track_rows = []
            for tid, st in track_stats.items():
                avg_y = float(np.mean(track_y_samples[tid])) if track_y_samples[tid] else 0.5
                if st["n"] >= 10 and avg_y >= 0.68:
                    role, team = "near_player", "near_player"
                elif st["n"] >= 10 and 0.30 <= avg_y < 0.68:
                    role, team = "far_player", "far_player"
                else:
                    role, team = "official_or_short", "official_other"
                track_roles[tid] = (role, team)
                track_rows.append((
                    vid, tid, "person", role, team, 0.85 if role != "official_or_short" else 0.5,
                    st["first_frame"], st["last_frame"], st["first_t"], st["last_t"],
                    st["n"], st["max_conf"], st["sum_conf"] / max(1, st["n"]), st["max_w"], st["max_h"],
                ))
            if track_rows:
                q("INSERT INTO tracks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", many=track_rows)

            for tid, (_, cr) in best_crops.items():
                cv2.imwrite(str(DATA / "crops" / f"{vid}_{tid}.jpg"), cr)

            # Bounce candidates
            bounces = detect_bounces(ball_points, fps, wide_frames)
            for idx_b, b in enumerate(bounces, 1):
                events_buf.append((
                    vid, b["t"], b["frame"], "bounce",
                    f"Estimated bounce #{idx_b}", "derived", b["conf"],
                    json.dumps({"x": b["x"], "y": b["y"]}),
                ))

            # Clean rally segments (>= 1.0s)
            clean_rallies = [
                {
                    "start_t": round(s["start_t"], 2),
                    "end_t": round(s["end_t"], 2),
                    "duration_s": round(s["end_t"] - s["start_t"], 2),
                    "start_frame": s["start_frame"],
                    "end_frame": s["end_frame"],
                }
                for s in rally_segments
                if (s["end_t"] - s["start_t"]) >= 1.0
            ]

            # Render annotated H.264 video
            set_job(vid, "running", 0.78, stage="Rendering annotated H.264 video")
            det_by_frame: dict[int, list[dict]] = defaultdict(list)
            for r in q("SELECT frame, tid, x1, y1, x2, y2 FROM dets WHERE vid=?", (vid,)):
                det_by_frame[r["frame"]].append(r)

            role_col = {
                "near_player": (80, 220, 255),
                "far_player": (120, 255, 140),
                "official_or_short": (170, 170, 170),
            }

            cap = cv2.VideoCapture(v["path"])
            enc = VideoEncoder(DATA / "annotated" / f"{vid}.mp4", fps, fw, fh, max_width=1280)
            fi = 0
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                for d in det_by_frame.get(fi, []):
                    rl = track_roles.get(d["tid"], ("official_or_short", "official_other"))[0]
                    col = role_col.get(rl, (170, 170, 170))
                    cv2.rectangle(fr, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), col, 2)
                    cv2.putText(
                        fr,
                        f"{rl.replace('_', ' ')} #{d['tid']}",
                        (int(d["x1"]), max(12, int(d["y1"]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        col,
                        1,
                    )
                if fi in ball_by_frame:
                    bx, by, _, _ = ball_by_frame[fi]
                    cv2.circle(fr, (int(bx), int(by)), 6, (0, 255, 255), 2)
                enc.write(fr)
                fi += 1
                if fi % 60 == 0:
                    set_job(vid, "running", 0.78 + 0.20 * (fi / max(1, i)), stage="Rendering annotated H.264 video")
            cap.release()
            enc.close()

            if events_buf:
                q("INSERT INTO events(vid, t, frame, kind, label, tier, conf, meta) VALUES(?,?,?,?,?,?,?,?)", many=events_buf)

            yolo_ball_n = sum(1 for v_ in ball_by_frame.values() if v_[3] == "yolo11s")
            hsv_ball_n = sum(1 for v_ in ball_by_frame.values() if v_[3] == "hsv_motion")
            wide_n = max(1, len(wide_frames))

            summary = {
                "sport": "tennis",
                "frames_processed": i,
                "wide_court_frames": len(wide_frames),
                "wide_court_pct": round(100.0 * len(wide_frames) / max(1, i), 1),
                "scene_cuts": scene_cuts,
                "rally_segments": clean_rallies,
                "total_tracks": len(track_stats),
                "role_counts": {
                    "near_player": sum(1 for rl, _ in track_roles.values() if rl == "near_player"),
                    "far_player": sum(1 for rl, _ in track_roles.values() if rl == "far_player"),
                    "official_or_short": sum(1 for rl, _ in track_roles.values() if rl == "official_or_short"),
                },
                "ball_frames_detected": len(ball_by_frame),
                "ball_yolo_frames": yolo_ball_n,
                "ball_hsv_motion_frames": hsv_ball_n,
                "ball_visibility_pct_in_rallies": round(100.0 * len(ball_by_frame) / wide_n, 1),
                "estimated_bounces": len(bounces),
                "bounces": bounces[:40],
                "calibration": {
                    "status": "normalized_court_view",
                    "line_calling_available": False,
                    "serve_speed_kmh_available": False,
                    "reason": "Monocular 2D broadcast view without verified 14-keypoint ITF court homography or 3D ball depth; Hawk-Eye line calls and exact serve speeds (km/h) are intentionally withheld.",
                },
                "tiers": {
                    "player_tracking": "detected",
                    "scene_cuts": "detected",
                    "ball_tracking": "estimated",
                    "bounce_detection": "derived",
                    "hawkeye_serve_speed": "unavailable",
                },
            }
            save_summary(vid, "tennis", summary)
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
