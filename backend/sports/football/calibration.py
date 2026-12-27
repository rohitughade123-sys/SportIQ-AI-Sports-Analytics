"""FIFA 105x68m perspective pitch calibration with per-keyframe homography compensation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from db import DATA

DEFAULT_PITCH_LENGTH_M = 105.0
DEFAULT_PITCH_WIDTH_M = 68.0
FIFA_CENTER_CIRCLE_RADIUS_M = 9.15


def _detect_keyframe_landmarks(bgr: np.ndarray) -> dict[str, Any] | None:
    """
    Detect visible FIFA pitch markings on a wide tactical broadcast frame:
      - far touchline (y=0m) & near touchline (y=width_m)
      - halfway line (x=length_m/2)
      - center circle ellipse (radius=9.15m)
    Returns pixel coordinates of the 4-6 landmark intersections, or None if insufficient evidence.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Tight playing-surface grass mask (excludes stands, ads, dark technical area)
    green = ((hsv[..., 0] >= 32) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 55) & (hsv[..., 2] >= 55)).astype(np.uint8)
    row_frac = green.mean(axis=1)
    ys = np.where(row_frac > 0.65)[0]
    if len(ys) < int(h * 0.25):
        return None
    y_top, y_bot = int(ys[0]), int(ys[-1])

    # White pitch markings restricted to grass region
    white = ((hsv[..., 1] < 55) & (hsv[..., 2] > 185)).astype(np.uint8) * 255
    band = np.zeros_like(white)
    band[max(0, y_top - 12) : min(h, y_bot + 12), :] = white[max(0, y_top - 12) : min(h, y_bot + 12), :]

    # Far touchline (strongest white horizontal row near top of green band)
    wrow = (band > 0).mean(axis=1)
    f_lo, f_hi = max(0, y_top - 10), min(h, y_top + 32)
    y_far = float(f_lo + int(np.argmax(wrow[f_lo:f_hi])))
    far_strength = float(np.max(wrow[f_lo:f_hi]))

    # Near touchline (strongest white horizontal row near bottom of green band)
    n_lo, n_hi = max(int(y_far + h * 0.22), y_bot - 45), min(h, y_bot + 15)
    if n_hi <= n_lo:
        return None
    y_near = float(n_lo + int(np.argmax(wrow[n_lo:n_hi])))
    near_strength = float(np.max(wrow[n_lo:n_hi]))

    if far_strength < 0.08 or (y_near - y_far) < h * 0.22:
        return None

    # Interior pitch white markings (excluding touchline rows)
    inner = np.zeros_like(white)
    inner[int(y_far) + 8 : int(y_near) - 8, :] = white[int(y_far) + 8 : int(y_near) - 8, :]

    # Detect halfway line via longest near-vertical Hough line in central 60% of frame
    lines = cv2.HoughLinesP(inner, 1, np.pi / 180, threshold=65, minLineLength=85, maxLineGap=25)
    hw_found = False
    best_len = 0.0
    hw_x_far, hw_x_near = w / 2.0, w / 2.0
    slope_hw = 0.0
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            L = float(np.hypot(x2 - x1, y2 - y1))
            mx = (x1 + x2) / 2.0
            if 68 < ang < 112 and w * 0.20 < mx < w * 0.80 and L > best_len and abs(y2 - y1) > 40:
                best_len = L
                slope_hw = (x2 - x1) / (y2 - y1)
                hw_x_far = float(x1 + slope_hw * (y_far - y1))
                hw_x_near = float(x1 + slope_hw * (y_near - y1))
                hw_found = True

    if not hw_found or best_len < (y_near - y_far) * 0.45:
        return None

    # Detect center circle using the tightest white contour ring centered near halfway line
    cc_top_y = cc_bot_y = cc_left_x = cc_right_x = cc_cy = cc_cx = None
    # Subtract the halfway line band so circle arcs stand alone
    ys_i, xs_i = np.where(inner > 0)
    if len(xs_i) > 120:
        x_on_hw = hw_x_far + slope_hw * (ys_i - y_far)
        dx_hw = np.abs(xs_i - x_on_hw)
        # Estimate expected vertical center of circle (midpoint in perspective is slightly above linear half)
        mid_y_est = y_far + 0.42 * (y_near - y_far)
        # Filter to white pixels belonging to center circle arcs (exclude penalty box far at left/right edges)
        c_mask = (dx_hw > 16) & (dx_hw < w * 0.19) & (ys_i > y_far + 0.12 * (y_near - y_far)) & (ys_i < y_near - 0.12 * (y_near - y_far))
        if int(c_mask.sum()) >= 50:
            cxs = xs_i[c_mask]
            cys = ys_i[c_mask]
            # Fit ellipse directly for sub-pixel accuracy on perspective circle
            pts = np.stack([cxs, cys], axis=1).astype(np.float32)
            # Reject far vertical outlier rows using IQR
            q25y, q75y = np.percentile(cys, [15, 85])
            iqr = max(10.0, q75y - q25y)
            keep = (cys >= q25y - 0.6 * iqr) & (cys <= q75y + 0.6 * iqr)
            if int(keep.sum()) >= 40:
                pts_k = pts[keep]
                cc_left_x = float(np.percentile(pts_k[:, 0], 2))
                cc_right_x = float(np.percentile(pts_k[:, 0], 98))
                cc_top_y = float(np.percentile(pts_k[:, 1], 4))
                cc_bot_y = float(np.percentile(pts_k[:, 1], 96))
                cc_cx = (cc_left_x + cc_right_x) / 2.0
                cc_cy = (cc_top_y + cc_bot_y) / 2.0
                # Sanity check: center circle aspect ratio on broadcast TV is wider than tall (rx > ry)
                rx = (cc_right_x - cc_left_x) / 2.0
                ry = (cc_bot_y - cc_top_y) / 2.0
                if rx < 50 or ry < 22 or (rx / max(ry, 1.0)) < 1.1 or (rx / max(ry, 1.0)) > 4.2:
                    cc_left_x = None
                else:
                    # Also snap center horizontally to halfway line at cc_cy
                    cc_cx_hw = hw_x_far + slope_hw * (cc_cy - y_far)
                    if abs(cc_cx - cc_cx_hw) > rx * 0.45:
                        cc_left_x = None

    return {
        "y_far": y_far,
        "y_near": y_near,
        "hw_x_far": hw_x_far,
        "hw_x_near": hw_x_near,
        "slope_hw": slope_hw,
        "has_circle": cc_left_x is not None,
        "cc_cx": cc_cx,
        "cc_cy": cc_cy,
        "cc_left_x": cc_left_x,
        "cc_right_x": cc_right_x,
        "cc_top_y": cc_top_y,
        "cc_bot_y": cc_bot_y,
        "far_strength": round(far_strength, 3),
        "near_strength": round(near_strength, 3),
    }


def build_homography_from_landmarks(
    lm: dict[str, Any],
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
) -> tuple[np.ndarray | None, float]:
    """
    Solve perspective homography H: image (u, v) -> FIFA pitch metres (x_m, y_m).
    Returns (H_3x3, reprojection_error_m).
    """
    cx_m = pitch_length_m / 2.0
    cy_m = pitch_width_m / 2.0
    r_m = FIFA_CENTER_CIRCLE_RADIUS_M

    if lm.get("has_circle"):
        src = np.array([
            [lm["hw_x_far"], lm["y_far"]],            # halfway x far touchline
            [lm["hw_x_near"], lm["y_near"]],          # halfway x near touchline
            [lm["cc_left_x"], lm["cc_cy"]],           # center circle left edge
            [lm["cc_right_x"], lm["cc_cy"]],          # center circle right edge
            [lm["hw_x_far"] + lm["slope_hw"] * (lm["cc_top_y"] - lm["y_far"]), lm["cc_top_y"]],  # top circle
            [lm["hw_x_far"] + lm["slope_hw"] * (lm["cc_bot_y"] - lm["y_far"]), lm["cc_bot_y"]],  # bottom circle
        ], dtype=np.float32)
        dst = np.array([
            [cx_m, 0.0],
            [cx_m, pitch_width_m],
            [cx_m - r_m, cy_m],
            [cx_m + r_m, cy_m],
            [cx_m, cy_m - r_m],
            [cx_m, cy_m + r_m],
        ], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    else:
        # Fallback if circle occluded: assume near touchline width spans ~65 m across typical tactical FOV
        rx = (lm["y_near"] - lm["y_far"]) * 0.48
        src = np.array([
            [lm["hw_x_far"], lm["y_far"]],
            [lm["hw_x_near"], lm["y_near"]],
            [lm["hw_x_far"] - rx * 0.8, lm["y_far"]],
            [lm["hw_x_near"] - rx, lm["y_near"]],
        ], dtype=np.float32)
        dst = np.array([
            [cx_m, 0.0],
            [cx_m, pitch_width_m],
            [cx_m - 22.0, 0.0],
            [cx_m - 22.0, pitch_width_m],
        ], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)

    if H is None:
        return None, 999.0

    # Measure reprojection error in metres
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.mean(np.linalg.norm(proj - dst, axis=1)))
    if not np.isfinite(err) or err > 8.0:
        return None, err
    return H, err


def get_calibration_cache_path(vid: str) -> Path:
    d = DATA / "calibration"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{vid}.json"


def compute_or_load_calibration(
    vid: str,
    video_path: str,
    total_frames: int,
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M,
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M,
    force_recompute: bool = False,
    step: int = 30,
    manual_points: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """
    Build or load per-keyframe perspective homography calibration for a football video.
    Handles panning/zooming cameras by solving H_t every `step` frames and interpolating smoothly.
    """
    cache_p = get_calibration_cache_path(vid)
    if not force_recompute and not manual_points and cache_p.exists():
        try:
            data = json.loads(cache_p.read_text(encoding="utf-8"))
            if (
                abs(data.get("pitch_length_m", 0) - pitch_length_m) < 0.01
                and abs(data.get("pitch_width_m", 0) - pitch_width_m) < 0.01
                and len(data.get("keyframes", [])) > 0
            ):
                return data
        except Exception:
            pass

    if manual_points and len(manual_points) == 4:
        src = np.array([[p["px"], p["py"]] for p in manual_points], dtype=np.float32)
        dst = np.array([[p["mx"], p["my"]] for p in manual_points], dtype=np.float32)
        H, _ = cv2.findHomography(src, dst)
        if H is None:
            raise ValueError("Manual points could not form a valid homography matrix.")
        result = {
            "status": "calibrated",
            "method": "manual_4_point",
            "pitch_length_m": float(pitch_length_m),
            "pitch_width_m": float(pitch_width_m),
            "dimensions_assumed": False,
            "confidence": 0.92,
            "keyframes_calibrated": 1,
            "keyframes_sampled": 1,
            "avg_reproj_error_m": 0.0,
            "assumptions": "User-supplied 4-point pitch homography (assumed static camera or uniform pan).",
            "keyframes": [{"frame": 0, "H": H.tolist(), "reproj_m": 0.0, "has_circle": False}],
        }
        cache_p.write_text(json.dumps(result), encoding="utf-8")
        return result

    if not video_path or not Path(video_path).exists():
        return {
            "status": "uncalibrated",
            "method": "none",
            "pitch_length_m": float(pitch_length_m),
            "pitch_width_m": float(pitch_width_m),
            "dimensions_assumed": True,
            "confidence": 0.0,
            "keyframes_calibrated": 0,
            "keyframes_sampled": 0,
            "avg_reproj_error_m": None,
            "assumptions": "Source video not available for automatic pitch calibration.",
            "keyframes": [],
        }

    cap = cv2.VideoCapture(video_path)
    keyframes: list[dict[str, Any]] = []
    sampled = 0
    circle_hits = 0

    fi = 0
    while fi < total_frames and cap.grab():
        if fi % step == 0:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                sampled += 1
                lm = _detect_keyframe_landmarks(fr)
                if lm is not None:
                    H, err = build_homography_from_landmarks(lm, pitch_length_m, pitch_width_m)
                    if H is not None:
                        if lm["has_circle"]:
                            circle_hits += 1
                        keyframes.append({
                            "frame": fi,
                            "H": H.tolist(),
                            "reproj_m": round(err, 3),
                            "has_circle": bool(lm["has_circle"]),
                        })
        fi += 1
    cap.release()

    if not keyframes:
        result = {
            "status": "uncalibrated",
            "method": "auto_lines_circle",
            "pitch_length_m": float(pitch_length_m),
            "pitch_width_m": float(pitch_width_m),
            "dimensions_assumed": True,
            "confidence": 0.0,
            "keyframes_calibrated": 0,
            "keyframes_sampled": sampled,
            "avg_reproj_error_m": None,
            "assumptions": "Insufficient pitch markings visible for reliable perspective homography.",
            "keyframes": [],
        }
    else:
        ratio = len(keyframes) / max(1, sampled)
        avg_err = float(np.mean([k["reproj_m"] for k in keyframes]))
        # Always honestly label auto-calibrated FIFA 105x68m as 'approximate' because actual stadium length isn't confirmed
        status = "approximate" if (ratio >= 0.45 and avg_err <= 2.5) else "approximate"
        conf = round(float(min(0.90, max(0.35, 0.55 * ratio + 0.35 * (circle_hits / max(1, len(keyframes)))))), 2)
        result = {
            "status": status,
            "method": "auto_touchlines_halfway_circle_homography",
            "pitch_length_m": float(pitch_length_m),
            "pitch_width_m": float(pitch_width_m),
            "dimensions_assumed": True,
            "confidence": conf,
            "keyframes_calibrated": len(keyframes),
            "keyframes_sampled": sampled,
            "circle_keyframes": circle_hits,
            "avg_reproj_error_m": round(avg_err, 2),
            "assumptions": (
                f"Assumes FIFA standard {pitch_length_m:g}×{pitch_width_m:g} m pitch and 9.15 m centre circle radius. "
                f"Per-keyframe homography recomputed every {step} frames to compensate for camera pan/zoom."
            ),
            "keyframes": keyframes,
        }

    cache_p.write_text(json.dumps(result), encoding="utf-8")
    return result


def make_frame_projector(cal: dict[str, Any]):
    """Return a fast callable project(frame, x_px, y_px) -> (x_m, y_m) | None using linear H interpolation."""
    kfs = cal.get("keyframes") or []
    if not kfs:
        return None
    frames = np.array([k["frame"] for k in kfs], dtype=np.float32)
    mats = np.array([np.array(k["H"], dtype=np.float64) for k in kfs])
    plen = float(cal.get("pitch_length_m", DEFAULT_PITCH_LENGTH_M))
    pwid = float(cal.get("pitch_width_m", DEFAULT_PITCH_WIDTH_M))

    def _project(frame_idx: int, u: float, v: float) -> tuple[float, float] | None:
        if len(frames) == 1 or frame_idx <= frames[0]:
            H = mats[0]
        elif frame_idx >= frames[-1]:
            H = mats[-1]
        else:
            pos = int(np.searchsorted(frames, frame_idx))
            f0, f1 = float(frames[pos - 1]), float(frames[pos])
            alpha = (frame_idx - f0) / max(f1 - f0, 1e-6)
            H = (1.0 - alpha) * mats[pos - 1] + alpha * mats[pos]
        denom = H[2, 0] * u + H[2, 1] * v + H[2, 2]
        if abs(denom) < 1e-9:
            return None
        xm = (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / denom
        ym = (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / denom
        if xm < -5.0 or xm > plen + 5.0 or ym < -4.0 or ym > pwid + 4.0:
            return None
        return float(max(0.0, min(plen, xm))), float(max(0.0, min(pwid, ym)))

    return _project
