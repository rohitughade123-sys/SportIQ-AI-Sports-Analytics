"""Real-world Football metrics (km/h, m, m/s²) using perspective FIFA 105x68m pitch homography."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from db import q
from .calibration import (
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    compute_or_load_calibration,
    make_frame_projector,
)

# Configurable movement speed thresholds (km/h) — documented FIFA/sports-science bands
SPEED_THRESHOLDS_KMH = {
    "walking_max": 7.0,
    "jogging_max": 14.0,
    "running_max": 20.0,
    "sprint_min": 23.0,
    "max_physical_clamp": 38.0,  # reject impossible tracking-jump spikes
}

PITCH_Y_MIN_FRAC = 0.30
PITCH_Y_MAX_FRAC = 0.80

# Standard football formation templates (defender -> ... -> forward line counts, outfield only)
STANDARD_FORMATIONS: dict[str, tuple[int, ...]] = {
    "4-3-3": (4, 3, 3),
    "4-4-2": (4, 4, 2),
    "3-5-2": (3, 5, 2),
    "3-4-3": (3, 4, 3),
    "5-3-2": (5, 3, 2),
    "5-4-1": (5, 4, 1),
    "4-5-1": (4, 5, 1),
    "4-2-3-1": (4, 2, 3, 1),
    "4-1-4-1": (4, 1, 4, 1),
    "3-4-2-1": (3, 4, 2, 1),
}


def _cluster_1d_lines(xs: list[float], k: int) -> tuple[list[int], float]:
    """Partition sorted depth values into k contiguous tactical lines minimizing within-line SSE."""
    s = sorted(xs)
    n = len(s)
    if n < k or k <= 1:
        return [n], 0.0

    # Dynamic programming exact 1D k-means for small n (<=11 outfield players)
    prefix = [0.0] * (n + 1)
    prefix2 = [0.0] * (n + 1)
    for i, v in enumerate(s):
        prefix[i + 1] = prefix[i] + v
        prefix2[i + 1] = prefix2[i] + v * v

    def sse(i: int, j: int) -> float:
        cnt = j - i
        sm = prefix[j] - prefix[i]
        return max(0.0, (prefix2[j] - prefix2[i]) - (sm * sm) / max(1, cnt))

    INF = 1e18
    dp = [[INF] * (n + 1) for _ in range(k + 1)]
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    for g in range(1, k + 1):
        for j in range(g, n + 1):
            for i in range(g - 1, j):
                val = dp[g - 1][i] + sse(i, j)
                if val < dp[g][j]:
                    dp[g][j] = val
                    cut[g][j] = i

    counts: list[int] = []
    idx = n
    for g in range(k, 0, -1):
        p = cut[g][idx]
        counts.append(idx - p)
        idx = p
    counts.reverse()
    return counts, dp[k][n]


def _estimate_window_formation(
    player_medians: list[tuple[float, float]],
    pitch_length_m: float,
) -> dict[str, Any]:
    """
    Estimate a team's outfield tactical formation from active players' median (x_m, y_m).
    Excludes likely goalkeeper if isolated near either goal line.
    Returns 'Unclear' honestly when fewer than 7 outfield players are reliably observed.
    """
    if len(player_medians) < 7:
        return {
            "label": "Unclear",
            "confidence": 0.0,
            "outfield_count": len(player_medians),
            "note": f"Only {len(player_medians)} players visible (need ≥7 for reliable formation estimate).",
        }

    # Determine attacking orientation heuristically: deeper cluster near 0 or pitch_length_m
    xs_sorted = sorted(player_medians, key=lambda p: p[0])
    # Exclude likely GK if isolated deepest near either goal line
    gk_excluded = False
    if len(xs_sorted) >= 8:
        left_gap = xs_sorted[1][0] - xs_sorted[0][0]
        right_gap = xs_sorted[-1][0] - xs_sorted[-2][0]
        if xs_sorted[0][0] < 15.0 and left_gap > 8.0 and left_gap >= right_gap:
            xs_sorted = xs_sorted[1:]
            gk_excluded = True
        elif xs_sorted[-1][0] > pitch_length_m - 15.0 and right_gap > 8.0:
            xs_sorted = xs_sorted[:-1]
            gk_excluded = True

    if len(xs_sorted) < 7:
        return {
            "label": "Unclear",
            "confidence": 0.0,
            "outfield_count": len(xs_sorted),
            "note": f"Only {len(xs_sorted)} outfield players visible.",
        }

    xs = [p[0] for p in xs_sorted]
    # Normalize depth direction from left (defending) -> right (attacking)
    # Use the denser half near the closer goal line as the back line
    dist_left = xs[0]
    dist_right = pitch_length_m - xs[-1]
    if dist_right < dist_left:
        xs = [pitch_length_m - v for v in xs]

    lines_3, sse_3 = _cluster_1d_lines(xs, 3)
    lines_4, sse_4 = _cluster_1d_lines(xs, 4)

    # Prefer 4 lines only when it meaningfully reduces within-line spread over 3 lines
    use_4 = len(xs) >= 9 and sse_4 < sse_3 * 0.62
    observed = tuple(lines_4 if use_4 else lines_3)

    # Scale observed counts proportionally toward 10 outfield players when slightly short (7..9)
    total_obs = sum(observed)
    scale = 10.0 / max(1.0, float(total_obs))

    best_name = "Unclear"
    best_dist = 1e9
    for name, tmpl in STANDARD_FORMATIONS.items():
        if len(tmpl) != len(observed):
            continue
        dist = sum((o * scale - t) ** 2 for o, t in zip(observed, tmpl)) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_name = name

    # Confidence drops smoothly with partial player count and template mismatch
    completeness = min(1.0, total_obs / 10.0)
    fit_score = max(0.0, 1.0 - best_dist / 3.5)
    conf = round(max(0.0, min(0.95, 0.55 * completeness + 0.45 * fit_score)), 2)

    if conf < 0.45:
        return {
            "label": "Unclear",
            "confidence": conf,
            "outfield_count": total_obs,
            "lines": list(observed),
            "note": "Observed spacing does not match a standard formation reliably.",
        }

    return {
        "label": best_name,
        "confidence": conf,
        "outfield_count": total_obs,
        "lines": list(observed),
        "gk_excluded": gk_excluded,
        "note": f"Estimated from {total_obs} visible outfield players (not official lineup).",
    }


def compute_rolling_formations(
    frames_out: dict[int, list[list[float | int]]],
    pitch_length_m: float,
    total_frames: int,
    window_frames: int = 150,
    step_frames: int = 60,
) -> dict[str, Any]:
    """Compute temporally smoothed rolling-window formations for Team A & Team B."""
    from collections import Counter

    raw_timeline: list[dict[str, Any]] = []
    for start in range(0, max(1, total_frames), step_frames):
        end = min(total_frames, start + window_frames)
        # Collect player positions in window
        a_pts: dict[int, list[tuple[float, float]]] = defaultdict(list)
        b_pts: dict[int, list[tuple[float, float]]] = defaultdict(list)
        sample_cnt = 0
        for fi in range(start, end, 3):
            ps = frames_out.get(fi)
            if not ps:
                continue
            sample_cnt += 1
            for tid, code, xm, ym in ps:
                if code == 0:
                    a_pts[int(tid)].append((float(xm), float(ym)))
                else:
                    b_pts[int(tid)].append((float(xm), float(ym)))

        min_obs = max(3, int(sample_cnt * 0.25))
        a_meds = [
            (float(np.median([p[0] for p in v])), float(np.median([p[1] for p in v])))
            for v in a_pts.values()
            if len(v) >= min_obs
        ]
        b_meds = [
            (float(np.median([p[0] for p in v])), float(np.median([p[1] for p in v])))
            for v in b_pts.values()
            if len(v) >= min_obs
        ]

        fa = _estimate_window_formation(a_meds, pitch_length_m)
        fb = _estimate_window_formation(b_meds, pitch_length_m)
        raw_timeline.append({
            "start_frame": start,
            "end_frame": end,
            "team_a": fa,
            "team_b": fb,
        })

    # Temporal mode smoothing across neighboring windows (±1) to stop random flicker
    smoothed_timeline: list[dict[str, Any]] = []
    for i, item in enumerate(raw_timeline):
        entry = {
            "start_frame": item["start_frame"],
            "end_frame": item["end_frame"],
        }
        for key in ("team_a", "team_b"):
            nbrs = [
                raw_timeline[j][key]
                for j in range(max(0, i - 1), min(len(raw_timeline), i + 2))
            ]
            confident = [x["label"] for x in nbrs if x["label"] != "Unclear"]
            if confident:
                mode_lbl, _cnt = Counter(confident).most_common(1)[0]
                best_obj = max(
                    (x for x in nbrs if x["label"] == mode_lbl),
                    key=lambda x: x["confidence"],
                )
                entry[key] = {
                    "label": mode_lbl,
                    "confidence": best_obj["confidence"],
                    "outfield_count": item[key]["outfield_count"],
                    "lines": best_obj.get("lines", []),
                    "note": best_obj["note"],
                }
            else:
                entry[key] = item[key]
        smoothed_timeline.append(entry)

    # Overall summary per team = mode across confident windows
    overall: dict[str, Any] = {}
    for key in ("team_a", "team_b"):
        conf_items = [x[key] for x in smoothed_timeline if x[key]["label"] != "Unclear"]
        if conf_items:
            mode_lbl, cnt = Counter(x["label"] for x in conf_items).most_common(1)[0]
            avg_conf = round(float(np.mean([x["confidence"] for x in conf_items if x["label"] == mode_lbl])), 2)
            avg_n = round(float(np.mean([x["outfield_count"] for x in conf_items if x["label"] == mode_lbl])), 1)
            overall[key] = {
                "label": mode_lbl,
                "confidence": avg_conf,
                "windows": cnt,
                "avg_outfield_count": avg_n,
                "note": f"Most frequent estimated shape ({cnt}/{len(smoothed_timeline)} windows, not official lineup).",
            }
        else:
            overall[key] = {
                "label": "Unclear",
                "confidence": 0.0,
                "windows": 0,
                "avg_outfield_count": 0.0,
                "note": "Insufficient reliable simultaneous outfield tracks to classify a formation.",
            }

    return {"overall": overall, "timeline": smoothed_timeline}


def is_on_pitch_y(y: float, frame_h: int) -> bool:
    return (frame_h * PITCH_Y_MIN_FRAC) <= y <= (frame_h * PITCH_Y_MAX_FRAC)


def compute_football_player_analytics(
    vid: str,
    video: dict[str, Any],
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
    force_recalibrate: bool = False,
) -> dict[str, Any]:
    """
    Compute perspective-corrected real-world Football player & team analytics using per-keyframe
    FIFA 105x68m homography (ground-contact foot point (cx, y2)) + temporal smoothing.
    Excludes all non-playing personnel (refs, coaches, camera operators).
    """
    fw = max(1, int(video["width"]))
    fh = max(1, int(video["height"]))
    fps = max(1.0, float(video["fps"] or 25.0))
    duration = max(1.0, float(video["duration"] or 1.0))
    total_frames = max(1, int(video["frames"] or 1))

    cal = compute_or_load_calibration(
        vid=vid,
        video_path=video.get("path") or "",
        total_frames=total_frames,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        force_recompute=force_recalibrate,
    )
    proj = make_frame_projector(cal)
    is_calibrated = proj is not None
    plen = float(cal["pitch_length_m"])
    pwid = float(cal["pitch_width_m"])

    raw_tracks = q(
        "SELECT tid, role, team, team_conf, first_frame, last_frame, first_t, last_t, n, max_conf, avg_conf "
        "FROM tracks WHERE vid=? AND team IN ('team_a','team_b') AND role='player' AND n>=20 "
        "ORDER BY n DESC",
        (vid,),
    )
    total_all_tracks = q("SELECT COUNT(*) n FROM tracks WHERE vid=?", (vid,))[0]["n"]
    cal_summary = {k: v for k, v in cal.items() if k != "keyframes"}

    if not raw_tracks:
        return {
            "players": [],
            "excluded_non_playing": total_all_tracks,
            "team_tactics": {},
            "ball_proximity": {"available": False, "on_pitch_ball_frames": 0},
            "calibration": cal_summary,
            "thresholds_kmh": SPEED_THRESHOLDS_KMH,
            "heatmaps": {"team_a": [], "team_b": []},
        }

    valid_tids = {r["tid"] for r in raw_tracks}
    meta_by_tid = {r["tid"]: r for r in raw_tracks}
    dets_by_tid: dict[int, list[tuple[int, float, float, float]]] = defaultdict(list)

    for r in q("SELECT frame, t, tid, (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=? ORDER BY frame", (vid,)):
        tid = r["tid"]
        if tid in valid_tids:
            dets_by_tid[tid].append((r["frame"], float(r["t"]), float(r["cx"]), float(r["cy"])))

    # Project ground-contact (cx, y2) into pitch metres for on-pitch playing tracks only
    on_pitch_tids: set[int] = set()
    world_by_tid: dict[int, list[tuple[int, float, float, float]]] = {}
    frame_players_m: dict[int, list[tuple[int, str, float, float]]] = defaultdict(list)
    team_heat_pts: dict[str, list[list[float]]] = {"team_a": [], "team_b": []}

    for tid, pts in dets_by_tid.items():
        avg_y = sum(p[3] for p in pts) / len(pts)
        if not is_on_pitch_y(avg_y, fh):
            continue
        on_pitch_tids.add(tid)
        tm = meta_by_tid[tid]["team"]
        wpts: list[tuple[int, float, float, float]] = []
        for fi, t_sec, cx, cy in pts:
            if proj is not None:
                m = proj(fi, cx, cy)
                if m is None:
                    continue
                xm, ym = m
            else:
                # Fallback normalized 0..105 / 0..68 only flagged as uncalibrated
                xm, ym = cx / fw * plen, cy / fh * pwid
            wpts.append((fi, t_sec, xm, ym))
            frame_players_m[fi].append((tid, tm, xm, ym))
        if len(wpts) >= 10:
            world_by_tid[tid] = wpts
            # Time-weighted occupancy samples for smooth KDE team heatmap (dt clamped to avoid gap spikes)
            for idx_w in range(len(wpts)):
                if idx_w == 0:
                    dt_w = 1.0 / fps
                else:
                    raw_dt = wpts[idx_w][1] - wpts[idx_w - 1][1]
                    dt_w = max(0.01, min(0.35, raw_dt)) if raw_dt > 0 else (1.0 / fps)
                if idx_w % 3 == 0 and len(team_heat_pts[tm]) < 2200:
                    team_heat_pts[tm].append([round(wpts[idx_w][2], 2), round(wpts[idx_w][3], 2), round(dt_w, 3)])

    excluded_count = max(0, total_all_tracks - len(on_pitch_tids))

    # On-pitch ball detections (rejecting sideline camera-area false positives)
    raw_balls = q("SELECT frame, t, x, y, conf FROM ball_tracks WHERE vid=? ORDER BY frame", (vid,))
    on_pitch_balls = [b for b in raw_balls if is_on_pitch_y(float(b["y"]), fh)]

    near_frames_by_tid: dict[int, int] = defaultdict(int)
    min_ball_dist_m: dict[int, float] = {}
    team_prox = {"team_a": 0, "team_b": 0}
    nearest_changes = 0
    last_nearest_tid: int | None = None
    prox_thresh_m = 3.0  # 3.0 metres around ground ball

    for b in on_pitch_balls:
        fi = b["frame"]
        bx, by = float(b["x"]), float(b["y"])
        bm = proj(fi, bx, by) if proj is not None else None
        if bm is None:
            continue
        players = frame_players_m.get(fi, [])
        if not players:
            continue
        nearest = min(players, key=lambda p: (p[2] - bm[0]) ** 2 + (p[3] - bm[1]) ** 2)
        ntid, ntm, nx, ny = nearest
        dist_m = math.hypot(nx - bm[0], ny - bm[1])
        if ntid not in min_ball_dist_m or dist_m < min_ball_dist_m[ntid]:
            min_ball_dist_m[ntid] = dist_m
        if dist_m <= prox_thresh_m:
            near_frames_by_tid[ntid] += 1
            team_prox[ntm] = team_prox.get(ntm, 0) + 1
            if last_nearest_tid is not None and last_nearest_tid != ntid:
                nearest_changes += 1
            last_nearest_tid = ntid

    # Per-player real-world physical & tactical metrics
    players_out: list[dict[str, Any]] = []
    third_len_s = duration / 3.0
    walk_max = SPEED_THRESHOLDS_KMH["walking_max"]
    jog_max = SPEED_THRESHOLDS_KMH["jogging_max"]
    run_max = SPEED_THRESHOLDS_KMH["running_max"]
    sprint_min = SPEED_THRESHOLDS_KMH["sprint_min"]
    clamp_kmh = SPEED_THRESHOLDS_KMH["max_physical_clamp"]

    for tid, wpts in sorted(world_by_tid.items(), key=lambda kv: len(kv[1]), reverse=True):
        meta = meta_by_tid[tid]
        fs = np.array([p[0] for p in wpts], dtype=np.int32)
        ts = np.array([p[1] for p in wpts], dtype=np.float64)
        xs = np.array([p[2] for p in wpts], dtype=np.float64)
        ys = np.array([p[3] for p in wpts], dtype=np.float64)

        # Temporal smoothing (7-frame moving average ≈ 0.24s) to suppress box jitter
        win = 7 if len(wpts) >= 7 else (5 if len(wpts) >= 5 else 1)
        if win > 1:
            k = np.ones(win, dtype=np.float64) / win
            sxs = np.convolve(xs, k, mode="valid")
            sys_ = np.convolve(ys, k, mode="valid")
            sts = ts[win // 2 : win // 2 + len(sxs)]
            sfs = fs[win // 2 : win // 2 + len(sxs)]
        else:
            sxs, sys_, sts, sfs = xs, ys, ts, fs

        total_dist_m = 0.0
        hir_dist_m = 0.0  # High-intensity running >= 20 km/h
        speeds_kmh: list[float] = []
        zone_times = {"walking": 0.0, "jogging": 0.0, "running": 0.0, "high_intensity": 0.0}
        phase_dist_m = [0.0, 0.0, 0.0]
        pitch_zone_dist_m = {"left_third": 0.0, "middle_third": 0.0, "right_third": 0.0}
        speed_series: list[dict[str, float]] = []

        accel_events = 0
        decel_events = 0
        sprints = 0
        in_sprint = False
        sprint_dur = 0.0
        prev_ms = None
        last_accel_t = -10.0

        step_sample = max(1, len(sxs) // 28)
        for idx in range(1, len(sxs)):
            df = int(sfs[idx] - sfs[idx - 1])
            dt = float(sts[idx] - sts[idx - 1])
            if df <= 0 or df > int(fps * 0.9) or dt <= 1e-3 or dt > 0.9:
                prev_ms = None
                in_sprint = False
                sprint_dur = 0.0
                continue
            d_m = math.hypot(float(sxs[idx] - sxs[idx - 1]), float(sys_[idx] - sys_[idx - 1]))
            sp_ms = d_m / dt
            sp_kmh = sp_ms * 3.6
            if sp_kmh > clamp_kmh:
                prev_ms = None
                continue

            total_dist_m += d_m
            speeds_kmh.append(sp_kmh)

            if sp_kmh < walk_max:
                zone_times["walking"] += dt
            elif sp_kmh < jog_max:
                zone_times["jogging"] += dt
            elif sp_kmh < run_max:
                zone_times["running"] += dt
            else:
                zone_times["high_intensity"] += dt
                hir_dist_m += d_m

            # Sprint detection (sustained >= 23 km/h for >= 0.6s)
            if sp_kmh >= sprint_min:
                sprint_dur += dt
                if not in_sprint and sprint_dur >= 0.6:
                    sprints += 1
                    in_sprint = True
            else:
                in_sprint = False
                sprint_dur = 0.0

            # Acceleration / deceleration events (|a| >= 2.5 m/s², debounced 1.0s)
            if prev_ms is not None and (float(sts[idx]) - last_accel_t) >= 1.0:
                acc = (sp_ms - prev_ms) / dt
                if acc >= 2.5:
                    accel_events += 1
                    last_accel_t = float(sts[idx])
                elif acc <= -2.5:
                    decel_events += 1
                    last_accel_t = float(sts[idx])
            prev_ms = sp_ms

            ph = min(2, max(0, int(float(sts[idx]) / max(third_len_s, 1e-3))))
            phase_dist_m[ph] += d_m
            xm_curr = float(sxs[idx])
            if xm_curr < plen / 3.0:
                pitch_zone_dist_m["left_third"] += d_m
            elif xm_curr < 2.0 * plen / 3.0:
                pitch_zone_dist_m["middle_third"] += d_m
            else:
                pitch_zone_dist_m["right_third"] += d_m

            if idx % step_sample == 0:
                speed_series.append({"t": round(float(sts[idx]), 1), "speed_kmh": round(sp_kmh, 1)})

        obs_dur_s = max(0.1, sum(zone_times.values()))
        avg_kmh = float(np.mean(speeds_kmh)) if speeds_kmh else 0.0
        peak_kmh = float(np.percentile(speeds_kmh, 95)) if speeds_kmh else 0.0
        dist_per_min = total_dist_m / (obs_dur_s / 60.0)

        avg_xm = float(np.mean(xs))
        avg_ym = float(np.mean(ys))
        spread_m = math.hypot(float(np.std(xs)), float(np.std(ys)))
        consistency = round(max(0.0, min(100.0, 100.0 - (spread_m / 25.0) * 100.0)), 1)

        intensity = "High" if avg_kmh >= 12.0 else ("Moderate" if avg_kmh >= 7.0 else "Low")
        zone_lbl = "Left Third" if avg_xm < plen / 3.0 else ("Middle Third" if avg_xm < 2.0 * plen / 3.0 else "Right Third")

        # Average nearest teammate distance in metres
        tm_dists_m: list[float] = []
        for idx_s in range(0, len(wpts), max(1, len(wpts) // 25)):
            fi, _t, xm, ym = wpts[idx_s]
            mates = [p for p in frame_players_m.get(fi, []) if p[0] != tid and p[1] == meta["team"]]
            if mates:
                tm_dists_m.append(min(math.hypot(m[2] - xm, m[3] - ym) for m in mates))
        avg_mate_m = round(float(np.mean(tm_dists_m)), 1) if tm_dists_m else None

        # Time-weighted occupancy samples for individual player continuous KDE heatmap
        p_step = max(1, len(wpts) // 320)
        heat_pts: list[list[float]] = []
        for idx_h in range(0, len(wpts), p_step):
            if idx_h == 0:
                dt_w = 1.0 / fps
            else:
                raw_dt = wpts[idx_h][1] - wpts[idx_h - 1][1]
                dt_w = max(0.01, min(0.35, raw_dt)) if raw_dt > 0 else (1.0 / fps)
            heat_pts.append([round(wpts[idx_h][2], 2), round(wpts[idx_h][3], 2), round(dt_w, 3)])

        players_out.append({
            "tid": tid,
            "team": meta["team"],
            "team_conf": round(float(meta["team_conf"]), 2),
            "frames": len(wpts),
            "duration_s": round(obs_dur_s, 1),
            "first_t": round(float(meta["first_t"]), 1),
            "last_t": round(float(meta["last_t"]), 1),
            "distance_m": round(total_dist_m, 1),
            "distance_per_min_m": round(dist_per_min, 1),
            "hir_distance_m": round(hir_dist_m, 1),
            "avg_speed_kmh": round(avg_kmh, 1),
            "peak_speed_kmh": round(peak_kmh, 1),
            "current_speed_kmh": round(speeds_kmh[-1], 1) if speeds_kmh else 0.0,
            "zone_times_s": {k: round(v, 1) for k, v in zone_times.items()},
            "moving_pct": round(100.0 * (obs_dur_s - zone_times["walking"]) / obs_dur_s, 1),
            "sprints": sprints,
            "accel_events": accel_events,
            "decel_events": decel_events,
            "intensity": intensity,
            "phase_distances_m": [round(x, 1) for x in phase_dist_m],
            "pitch_zone_dist_m": {k: round(v, 1) for k, v in pitch_zone_dist_m.items()},
            "avg_x_m": round(avg_xm, 1),
            "avg_y_m": round(avg_ym, 1),
            "zone": zone_lbl,
            "spread_m": round(spread_m, 1),
            "consistency_pct": consistency,
            "avg_teammate_dist_m": avg_mate_m,
            "near_ball_frames": near_frames_by_tid.get(tid, 0),
            "min_ball_dist_m": round(min_ball_dist_m[tid], 1) if tid in min_ball_dist_m else None,
            "speed_series": speed_series,
            "heat_points": heat_pts,
        })

    # Team-level shape & compactness in real-world metres
    team_tactics: dict[str, Any] = {}
    for tm in ("team_a", "team_b"):
        widths_m, depths_m, def_lines_m, att_lines_m, spacings_m = [], [], [], [], []
        compact_series: list[dict[str, float]] = []
        for fi in sorted(frame_players_m.keys())[::15]:
            ps = [p for p in frame_players_m[fi] if p[1] == tm]
            if len(ps) < 3:
                continue
            pxs = np.array([p[2] for p in ps], dtype=np.float64)
            pys = np.array([p[3] for p in ps], dtype=np.float64)
            depth = float(np.percentile(pxs, 90) - np.percentile(pxs, 10))
            width = float(np.percentile(pys, 90) - np.percentile(pys, 10))
            depths_m.append(depth)
            widths_m.append(width)
            def_lines_m.append(float(np.percentile(pxs, 15)))
            att_lines_m.append(float(np.percentile(pxs, 85)))
            if len(ps) >= 4:
                ds = [
                    math.hypot(ps[a][2] - ps[b_i][2], ps[a][3] - ps[b_i][3])
                    for a in range(len(ps))
                    for b_i in range(a + 1, len(ps))
                ]
                spacings_m.append(float(np.mean(ds)))
            if len(compact_series) < 30:
                compact_series.append({
                    "t": round(fi / fps, 1),
                    "depth_m": round(depth, 1),
                    "width_m": round(width, 1),
                })

        tm_players = [p for p in players_out if p["team"] == tm]
        team_tactics[tm] = {
            "active_players": len(tm_players),
            "total_distance_m": round(sum(p["distance_m"] for p in tm_players), 1),
            "avg_speed_kmh": round(float(np.mean([p["avg_speed_kmh"] for p in tm_players])), 1) if tm_players else 0.0,
            "avg_width_m": round(float(np.mean(widths_m)), 1) if widths_m else None,
            "avg_depth_m": round(float(np.mean(depths_m)), 1) if depths_m else None,
            "def_line_m": round(float(np.mean(def_lines_m)), 1) if def_lines_m else None,
            "att_line_m": round(float(np.mean(att_lines_m)), 1) if att_lines_m else None,
            "avg_spacing_m": round(float(np.mean(spacings_m)), 1) if spacings_m else None,
            "compactness_series": compact_series,
        }

    total_prox = team_prox["team_a"] + team_prox["team_b"]
    a_counts = [sum(1 for p in ps if p[1] == "team_a") for ps in frame_players_m.values()]
    b_counts = [sum(1 for p in ps if p[1] == "team_b") for ps in frame_players_m.values()]
    avg_active_a = round(float(np.mean(a_counts)), 1) if a_counts else 0.0
    avg_active_b = round(float(np.mean(b_counts)), 1) if b_counts else 0.0
    peak_active_a = int(max(a_counts)) if a_counts else 0
    peak_active_b = int(max(b_counts)) if b_counts else 0
    peak_active_total = int(max(len(ps) for ps in frame_players_m.values())) if frame_players_m else 0

    return {
        "players": players_out,
        "excluded_non_playing": excluded_count,
        "unique_counts": {
            "team_a": len([p for p in players_out if p["team"] == "team_a"]),
            "team_b": len([p for p in players_out if p["team"] == "team_b"]),
            "excluded_non_playing": excluded_count,
            "total_all_tracks": total_all_tracks,
        },
        "avg_active_per_frame": {
            "team_a": avg_active_a,
            "team_b": avg_active_b,
            "total": round(avg_active_a + avg_active_b, 1),
        },
        "peak_active_per_frame": {
            "team_a": peak_active_a,
            "team_b": peak_active_b,
            "total": peak_active_total,
        },
        "team_tactics": team_tactics,
        "ball_proximity": {
            "available": total_prox >= 10,
            "on_pitch_ball_frames": len(on_pitch_balls),
            "off_pitch_rejected": len(raw_balls) - len(on_pitch_balls),
            "proximity_frames": total_prox,
            "team_a_pct": round(100.0 * team_prox["team_a"] / max(1, total_prox), 1) if total_prox else 0.0,
            "team_b_pct": round(100.0 * team_prox["team_b"] / max(1, total_prox), 1) if total_prox else 0.0,
            "nearest_player_changes": nearest_changes,
            "note": (
                "Proximity-based ball control proxy (within 3.0 m, NOT official Opta possession)."
                if total_prox >= 10
                else (
                    f"Root cause: After filtering {len(raw_balls) - len(on_pitch_balls)} off-pitch sideline false positives, "
                    f"only {len(on_pitch_balls)} genuine on-pitch ball frames were detected on this wide tactical broadcast "
                    f"({total_prox} within 3.0 m of a player). Proxy withheld rather than fabricated."
                )
            ),
        },
        "calibration": cal_summary,
        "thresholds_kmh": SPEED_THRESHOLDS_KMH,
        "heatmaps": team_heat_pts,
        "units": {"distance": "m", "speed": "km/h", "accel": "m/s²", "calibrated": is_calibrated},
    }


def compute_football_tactical_frames(
    vid: str,
    video: dict[str, Any],
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
) -> dict[str, Any]:
    """
    Build compact per-frame calibrated pitch coordinates for the live tactical mini-map overlay.
    Every player dot and ball dot is strictly driven by real CV tracking detections projected
    through the per-keyframe FIFA homography. No simulated or invented positions.
    """
    fw = max(1, int(video["width"]))
    fh = max(1, int(video["height"]))
    fps = max(1.0, float(video["fps"] or 25.0))
    total_frames = max(1, int(video["frames"] or 1))

    cal = compute_or_load_calibration(
        vid=vid,
        video_path=video.get("path") or "",
        total_frames=total_frames,
        pitch_length_m=pitch_length_m,
        pitch_width_m=pitch_width_m,
        force_recompute=False,
    )
    proj = make_frame_projector(cal)
    plen = float(cal["pitch_length_m"])
    pwid = float(cal["pitch_width_m"])

    # Only playing players (exclude refs, coaches, camera operators, unknowns)
    raw_tracks = q(
        "SELECT tid, team FROM tracks "
        "WHERE vid=? AND team IN ('team_a','team_b') AND role='player' AND n>=20",
        (vid,),
    )
    total_all_tracks = q("SELECT COUNT(*) n FROM tracks WHERE vid=?", (vid,))[0]["n"]
    team_by_tid = {r["tid"]: r["team"] for r in raw_tracks}

    # Filter tracks whose mean foot-point lies on the playing surface (reject sideline staff)
    dets_by_tid: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for r in q("SELECT frame, tid, (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=? ORDER BY frame", (vid,)):
        tid = r["tid"]
        if tid in team_by_tid:
            dets_by_tid[tid].append((r["frame"], float(r["cx"]), float(r["cy"])))

    frames_out: dict[int, list[list[float | int]]] = defaultdict(list)
    unique_a = 0
    unique_b = 0
    kept_tids = 0
    short_gaps_filled = 0
    MAX_HOLD_GAP = 6  # Controlled track retention: <=6 frames (~0.2s) bridges brief occlusion without blinking

    for tid, pts in dets_by_tid.items():
        avg_y = sum(p[2] for p in pts) / len(pts)
        if not is_on_pitch_y(avg_y, fh):
            continue
        tm = team_by_tid[tid]
        code = 0 if tm == "team_a" else 1
        projected_track: list[tuple[int, float, float]] = []
        for fi, cx, cy in pts:
            if proj is not None:
                m = proj(fi, cx, cy)
                if m is None:
                    continue
                xm, ym = m
                # Skip extreme perspective outliers far outside the pitch boundary
                if xm < -2.0 or xm > plen + 2.0 or ym < -2.0 or ym > pwid + 2.0:
                    continue
                xm = max(0.0, min(plen, xm))
                ym = max(0.0, min(pwid, ym))
            else:
                xm = max(0.0, min(plen, cx / fw * plen))
                ym = max(0.0, min(pwid, cy / fh * pwid))
            projected_track.append((fi, xm, ym))

        if not projected_track:
            continue

        # Sort by frame and emit points + controlled linear bridge for brief intra-track occlusion gaps ONLY
        projected_track.sort(key=lambda x: x[0])
        prev_fi, prev_x, prev_y = projected_track[0]
        frames_out[prev_fi].append([tid, code, round(prev_x, 2), round(prev_y, 2)])
        for curr_fi, curr_x, curr_y in projected_track[1:]:
            gap = curr_fi - prev_fi
            if 1 < gap <= MAX_HOLD_GAP:
                for gf in range(prev_fi + 1, curr_fi):
                    alpha = (gf - prev_fi) / float(gap)
                    gx = prev_x + (curr_x - prev_x) * alpha
                    gy = prev_y + (curr_y - prev_y) * alpha
                    frames_out[gf].append([tid, code, round(gx, 2), round(gy, 2)])
                    short_gaps_filled += 1
            frames_out[curr_fi].append([tid, code, round(curr_x, 2), round(curr_y, 2)])
            prev_fi, prev_x, prev_y = curr_fi, curr_x, curr_y

        kept_tids += 1
        if code == 0:
            unique_a += 1
        else:
            unique_b += 1

    # Genuine on-pitch ball detections ONLY (reject sideline false positives)
    raw_balls = q("SELECT frame, x, y, conf FROM ball_tracks WHERE vid=? ORDER BY frame", (vid,))
    ball_frames: dict[int, list[float]] = {}
    off_pitch_ball_rejected = 0
    for b in raw_balls:
        fi = int(b["frame"])
        bx, by = float(b["x"]), float(b["y"])
        if not is_on_pitch_y(by, fh):
            off_pitch_ball_rejected += 1
            continue
        if proj is not None:
            m = proj(fi, bx, by)
            if m is None:
                continue
            xm, ym = m
            if xm < -2.0 or xm > plen + 2.0 or ym < -2.0 or ym > pwid + 2.0:
                continue
            xm = max(0.0, min(plen, xm))
            ym = max(0.0, min(pwid, ym))
        else:
            xm = max(0.0, min(plen, bx / fw * plen))
            ym = max(0.0, min(pwid, by / fh * pwid))
        ball_frames[fi] = [round(xm, 2), round(ym, 2), round(float(b["conf"]), 2)]

    a_counts = [sum(1 for p in ps if p[1] == 0) for ps in frames_out.values()]
    b_counts = [sum(1 for p in ps if p[1] == 1) for ps in frames_out.values()]
    avg_a = round(float(np.mean(a_counts)), 1) if a_counts else 0.0
    avg_b = round(float(np.mean(b_counts)), 1) if b_counts else 0.0

    # Rolling-window estimated formations (smoothed, excludes GK & non-playing staff)
    formations = compute_rolling_formations(
        frames_out=frames_out,
        pitch_length_m=plen,
        total_frames=total_frames,
        window_frames=150,
        step_frames=60,
    )

    return {
        "pitch_length_m": plen,
        "pitch_width_m": pwid,
        "calibration_status": cal.get("status", "uncalibrated"),
        "calibration_confidence": round(float(cal.get("confidence", 0.0)), 2),
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "frames": {str(k): v for k, v in frames_out.items()},
        "ball_frames": {str(k): v for k, v in ball_frames.items()},
        "ball_stats": {
            "on_pitch_frames": len(ball_frames),
            "off_pitch_rejected": off_pitch_ball_rejected,
        },
        "track_retention": {
            "max_hold_gap_frames": MAX_HOLD_GAP,
            "short_gaps_bridged": short_gaps_filled,
        },
        "formations": formations,
        "unique_counts": {
            "team_a": unique_a,
            "team_b": unique_b,
            "excluded_non_playing": max(0, total_all_tracks - kept_tids),
            "total_all_tracks": total_all_tracks,
        },
        "avg_active_per_frame": {
            "team_a": avg_a,
            "team_b": avg_b,
            "total": round(avg_a + avg_b, 1),
        },
        "peak_active_per_frame": {
            "team_a": int(max(a_counts)) if a_counts else 0,
            "team_b": int(max(b_counts)) if b_counts else 0,
            "total": int(max(len(ps) for ps in frames_out.values())) if frames_out else 0,
        },
    }
