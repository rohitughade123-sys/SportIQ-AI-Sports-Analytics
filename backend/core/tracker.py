"""FPS-aware tracker configs and shared YOLO11s model resolver."""
from __future__ import annotations

import os
from pathlib import Path


def resolve_yolo_weights() -> str:
    env = os.environ.get("YOLO_WEIGHTS")
    if env and Path(env).exists():
        return env
    backend_dir = Path(__file__).resolve().parent.parent
    for candidate in (
        backend_dir / "yolo11s.pt",
        backend_dir.parent / "data" / "models" / "yolo11s.pt",
    ):
        if candidate.exists():
            return str(candidate)
    return "yolo11s.pt"


def write_botsort_yaml(fps: float, out_dir: Path, use_gmc: bool = True) -> Path:
    """BoT-SORT config with FPS-scaled occlusion buffer and optional Sparse Optical Flow GMC."""
    buf = max(30, min(150, int(round(fps * 2.5))))
    gmc = "sparseOptFlow" if use_gmc else "none"
    cfg = (
        "tracker_type: botsort\n"
        "track_high_thresh: 0.28\n"
        "track_low_thresh: 0.10\n"
        "new_track_thresh: 0.35\n"
        f"track_buffer: {buf}\n"
        "match_thresh: 0.80\n"
        "fuse_score: True\n"
        f"gmc_method: {gmc}\n"
        "proximity_thresh: 0.5\n"
        "appearance_thresh: 0.25\n"
        "with_reid: False\n"
    )
    p = out_dir / f"botsort_fps{int(round(fps))}.yaml"
    p.write_text(cfg, encoding="utf-8")
    return p


def write_bytetrack_yaml(fps: float, out_dir: Path) -> Path:
    """ByteTrack config with FPS-scaled occlusion buffer for fixed-camera sports."""
    buf = max(30, min(150, int(round(fps * 2.5))))
    cfg = (
        "tracker_type: bytetrack\n"
        "track_high_thresh: 0.28\n"
        "track_low_thresh: 0.10\n"
        "new_track_thresh: 0.35\n"
        f"track_buffer: {buf}\n"
        "match_thresh: 0.80\n"
        "fuse_score: True\n"
    )
    p = out_dir / f"bytetrack_fps{int(round(fps))}.yaml"
    p.write_text(cfg, encoding="utf-8")
    return p
