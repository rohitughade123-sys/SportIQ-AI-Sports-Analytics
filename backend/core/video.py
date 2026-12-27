"""Sequential video I/O, FFmpeg H.264 writer, crop helper, and shot-boundary detection."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def crop_img(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: float = 0.08) -> np.ndarray | None:
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    a, b = max(0, int(x1 - bw * pad)), max(0, int(y1 - bh * pad))
    c, d = min(w, int(x2 + bw * pad)), min(h, int(y2 + bh * pad))
    cr = img[b:d, a:c]
    if cr.size == 0:
        return None
    s = max(1.0, 260.0 / max(cr.shape[:2]))
    return cv2.resize(cr, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1.0 else cr


def compute_hist(bgr: np.ndarray) -> np.ndarray:
    """Fast HSV color histogram for broadcast shot-boundary detection."""
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def is_scene_cut(prev_hist: np.ndarray | None, curr_hist: np.ndarray, thresh: float = 0.55) -> bool:
    if prev_hist is None:
        return False
    corr = cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_CORREL)
    return float(corr) < thresh


class VideoEncoder:
    """Browser-playable H.264 MP4 encoder using FFmpeg libx264 with OpenCV mp4v fallback."""

    def __init__(self, out_path: Path, fps: float, width: int, height: int, max_width: int = 1280):
        self.out_path = out_path
        if width > max_width:
            scale = max_width / width
            self.out_w = (int(round(width * scale)) // 2) * 2
            self.out_h = (int(round(height * scale)) // 2) * 2
        else:
            self.out_w = (width // 2) * 2
            self.out_h = (height // 2) * 2

        self.proc = None
        self.cv_writer = None
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.out_w}x{self.out_h}",
                "-r",
                f"{fps:.3f}",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            try:
                self.proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except Exception:
                self.proc = None

        if self.proc is None:
            self.cv_writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (self.out_w, self.out_h),
            )

    def write(self, frame: np.ndarray):
        if frame.shape[1] != self.out_w or frame.shape[0] != self.out_h:
            frame = cv2.resize(frame, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(frame.tobytes())
        elif self.cv_writer is not None:
            self.cv_writer.write(frame)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None
        if self.cv_writer is not None:
            self.cv_writer.release()
            self.cv_writer = None
