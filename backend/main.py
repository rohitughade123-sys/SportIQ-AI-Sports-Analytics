"""SportIQ AI — FastAPI backend entry point (Football & Tennis ONLY)."""
from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from core.video import crop_img
from db import (
    DATA,
    VALID_SPORTS,
    delete_video_completely,
    get_summary,
    init_db,
    q,
    set_job,
)
from pydantic import BaseModel
from sports.football.analytics import (
    compute_football_player_analytics,
    compute_football_tactical_frames,
)
from sports.football.calibration import compute_or_load_calibration

init_db()
DEMO_ONLY = os.environ.get("SPORTIQ_DEMO_ONLY", "0") == "1"
JOB = threading.Lock()  # One heavy GPU/RAM video job at a time (8 GB laptop safe)

app = FastAPI(
    title="SportIQ AI",
    description="Multi-Sport Performance & Tactical Intelligence API (Football & Tennis).",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5174", "http://localhost:5174"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_video_row(vid: str) -> dict:
    r = q("SELECT * FROM videos WHERE id=?", (vid,))
    if not r:
        raise HTTPException(404, "Video not found")
    if DEMO_ONLY and not r[0].get("is_demo"):
        raise HTTPException(404, "Video not found")
    return r[0]


def _sanitize(v: dict) -> dict:
    out = dict(v)
    out.pop("path", None)
    return out


def _vpath(v: dict) -> str:
    p = v.get("path")
    if p and Path(p).exists():
        return p
    if p:
        by_name = DATA / "videos" / Path(p.replace("\\", "/")).name
        if by_name.exists():
            return str(by_name)
    ann = DATA / "annotated" / f"{v['id']}.mp4"
    if ann.exists():
        return str(ann)
    raise HTTPException(404, "Video file not available")


@app.get("/api/health")
def health():
    return {"ok": True, "sports": list(VALID_SPORTS), "demo_only": DEMO_ONLY}


@app.get("/api/system")
def system():
    info: dict = {"sports": list(VALID_SPORTS), "demo_only": DEMO_ONLY}
    if DEMO_ONLY:
        info.update({"cuda": False, "device": "Precomputed Demo Mode (Read-Only)"})
        return info
    try:
        import torch

        cuda = torch.cuda.is_available()
        info.update({
            "torch": torch.__version__,
            "cuda": cuda,
            "device": torch.cuda.get_device_name(0) if cuda else "CPU",
        })
    except Exception as e:
        info.update({"cuda": False, "device": "CPU", "error": str(e)})
    return info


@app.get("/api/videos")
def list_videos(sport: str | None = Query(default=None)):
    demo_clause = "is_demo=1 AND " if DEMO_ONLY else ""
    if sport is not None:
        if sport not in VALID_SPORTS:
            raise HTTPException(400, f"Unsupported sport '{sport}'. Supported: football, tennis")
        rows = q(
            f"SELECT * FROM videos WHERE {demo_clause}sport=? ORDER BY is_demo DESC, rowid DESC",
            (sport,),
        )
    else:
        where = "WHERE is_demo=1 " if DEMO_ONLY else ""
        rows = q(f"SELECT * FROM videos {where}ORDER BY is_demo DESC, rowid DESC")
    return [_sanitize(r) for r in rows]


@app.post("/api/videos")
async def upload(sport: str = Form(...), file: UploadFile = File(...)):
    if DEMO_ONLY:
        raise HTTPException(403, "Uploads are disabled in public demo-only mode.")
    sport = sport.strip().lower()
    if sport not in VALID_SPORTS:
        raise HTTPException(400, f"Unsupported sport '{sport}'. SportIQ supports only: football, tennis.")
    vid = uuid.uuid4().hex[:8]
    ext = Path(file.filename or "v.mp4").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(400, "Unsupported video format")
    p = DATA / "videos" / f"{vid}{ext}"
    with open(p, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    cap = cv2.VideoCapture(str(p))
    ok = cap.isOpened()
    fps, n, w, h = cap.get(5) or 0, int(cap.get(7) or 0), int(cap.get(3)), int(cap.get(4))
    cap.release()
    if not ok or n <= 0 or fps <= 0 or w <= 0:
        p.unlink(missing_ok=True)
        raise HTTPException(400, "Could not read video (corrupted or unsupported codec)")
    q(
        "INSERT INTO videos(id, name, sport, path, fps, width, height, frames, duration, status, progress, error, device, is_demo, owner_session, created_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (vid, file.filename, sport, str(p), fps, w, h, n, n / fps, "uploaded", 0, None, None, 0, None, time.time()),
    )
    return _sanitize(_get_video_row(vid))


@app.get("/api/videos/{vid}")
def get_video(vid: str):
    return _sanitize(_get_video_row(vid))


@app.delete("/api/videos/{vid}")
def delete_video(vid: str):
    if DEMO_ONLY:
        raise HTTPException(403, "Deleting videos is disabled in public demo-only mode.")
    v = _get_video_row(vid)
    if v.get("is_demo"):
        raise HTTPException(400, "Cannot delete a default demo video.")
    delete_video_completely(vid)
    return {"ok": True}


@app.post("/api/videos/{vid}/analyze")
def analyze(vid: str, imgsz: int = 640):
    if DEMO_ONLY:
        raise HTTPException(403, "New ML analysis is disabled in public demo-only mode.")
    v = _get_video_row(vid)
    if v["status"] == "processing":
        raise HTTPException(409, "Already processing")
    size = max(416, min(1280, imgsz))
    q("UPDATE videos SET status='processing', progress=0, error=NULL WHERE id=?", (vid,))
    set_job(vid, "running", 0.0, stage="Queued")
    if v["sport"] == "football":
        from sports.football.pipeline import run_football_analysis as fn
    else:
        from sports.tennis.pipeline import run_tennis_analysis as fn
    threading.Thread(target=fn, args=(vid, size, JOB), daemon=True).start()
    return {"ok": True, "sport": v["sport"]}


@app.get("/api/videos/{vid}/status")
def status(vid: str):
    _get_video_row(vid)
    r = q("SELECT * FROM jobs WHERE vid=?", (vid,))
    return r[0] if r else {"vid": vid, "state": "idle", "progress": 0.0, "stage": "", "error": None}


@app.get("/api/videos/{vid}/file")
def video_file(vid: str):
    v = _get_video_row(vid)
    return FileResponse(_vpath(v), media_type="video/mp4")


@app.get("/api/videos/{vid}/annotated")
def annotated(vid: str):
    _get_video_row(vid)
    p = DATA / "annotated" / f"{vid}.mp4"
    if not p.exists():
        raise HTTPException(404, "No annotated video yet")
    return FileResponse(p, media_type="video/mp4", filename=f"sportiq_{vid}_annotated.mp4")


@app.get("/api/videos/{vid}/detections")
def detections(vid: str):
    _get_video_row(vid)
    team_map = {r["tid"]: r["team"] for r in q("SELECT tid, team FROM tracks WHERE vid=?", (vid,))}
    fr: dict[int, list] = defaultdict(list)
    for r in q("SELECT frame, tid, conf, x1, y1, x2, y2 FROM dets WHERE vid=? ORDER BY frame", (vid,)):
        fr[r["frame"]].append([
            r["tid"],
            team_map.get(r["tid"], "unknown"),
            round(r["conf"], 2),
            round(r["x1"]),
            round(r["y1"]),
            round(r["x2"]),
            round(r["y2"]),
        ])
    return {"frames": fr}


@app.get("/api/videos/{vid}/ball")
def ball_tracks(vid: str):
    _get_video_row(vid)
    rows = q("SELECT frame, t, x, y, conf, source, interpolated FROM ball_tracks WHERE vid=? ORDER BY frame", (vid,))
    return {"points": rows}


@app.get("/api/videos/{vid}/tracks")
def tracks(vid: str):
    _get_video_row(vid)
    return q("SELECT * FROM tracks WHERE vid=? ORDER BY n DESC, first_t", (vid,))


@app.get("/api/videos/{vid}/tracks/{tid}")
def track_detail(vid: str, tid: int):
    _get_video_row(vid)
    tm = q("SELECT * FROM tracks WHERE vid=? AND tid=?", (vid, tid))
    if not tm:
        raise HTTPException(404, "Track not found")
    rows = q("SELECT frame, t, conf, x1, y1, x2, y2 FROM dets WHERE vid=? AND tid=? ORDER BY frame", (vid, tid))
    step = max(1, len(rows) // 250)
    return {
        **tm[0],
        "trail": [[round((r["x1"] + r["x2"]) / 2.0, 1), round(r["y2"], 1), round(r["t"], 2)] for r in rows[::step]],
    }


@app.get("/api/videos/{vid}/tracks/{tid}/crop")
def track_crop(vid: str, tid: int):
    _get_video_row(vid)
    p = DATA / "crops" / f"{vid}_{tid}.jpg"
    if not p.exists():
        raise HTTPException(404, "Crop not found")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/videos/{vid}/events")
def events(vid: str):
    _get_video_row(vid)
    rows = q("SELECT id, t, frame, kind, label, tier, conf, meta FROM events WHERE vid=? ORDER BY t", (vid,))
    for r in rows:
        try:
            r["meta"] = json.loads(r["meta"]) if r.get("meta") else {}
        except Exception:
            r["meta"] = {}
    return rows


@app.get("/api/videos/{vid}/analytics")
def analytics(vid: str):
    v = _get_video_row(vid)
    summary = get_summary(vid) or {}
    tracks_rows = q("SELECT * FROM tracks WHERE vid=? ORDER BY n DESC", (vid,))
    events_rows = q("SELECT id, t, frame, kind, label, tier, conf, meta FROM events WHERE vid=? ORDER BY t", (vid,))
    for r in events_rows:
        try:
            r["meta"] = json.loads(r["meta"]) if r.get("meta") else {}
        except Exception:
            r["meta"] = {}
    return {
        "sport": v["sport"],
        "video": _sanitize(v),
        "summary": summary,
        "tracks_count": len(tracks_rows),
        "events": events_rows,
    }


class CalibrationUpdate(BaseModel):
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    manual_points: list[dict[str, float]] | None = None


@app.get("/api/videos/{vid}/football/stats")
def football_stats(vid: str, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    v = _get_video_row(vid)
    if v["sport"] != "football":
        raise HTTPException(400, "Football stats are available only for football videos")
    plen = max(60.0, min(130.0, pitch_length_m))
    pwid = max(40.0, min(100.0, pitch_width_m))
    return compute_football_player_analytics(vid, v, pitch_length_m=plen, pitch_width_m=pwid)


@app.get("/api/videos/{vid}/football/tactical-frames")
def football_tactical_frames(vid: str, pitch_length_m: float = 105.0, pitch_width_m: float = 68.0):
    v = _get_video_row(vid)
    if v["sport"] != "football":
        raise HTTPException(400, "Tactical mini-map frames are available only for football videos")
    plen = max(60.0, min(130.0, pitch_length_m))
    pwid = max(40.0, min(100.0, pitch_width_m))
    return compute_football_tactical_frames(vid, v, pitch_length_m=plen, pitch_width_m=pwid)


@app.post("/api/videos/{vid}/football/calibration")
def football_calibration(vid: str, body: CalibrationUpdate):
    if DEMO_ONLY:
        raise HTTPException(403, "Recalibration is disabled in public demo-only mode.")
    v = _get_video_row(vid)
    if v["sport"] != "football":
        raise HTTPException(400, "Pitch calibration is available only for football videos")
    plen = max(60.0, min(130.0, body.pitch_length_m))
    pwid = max(40.0, min(100.0, body.pitch_width_m))
    cal = compute_or_load_calibration(
        vid=vid,
        video_path=v.get("path") or "",
        total_frames=max(1, int(v["frames"] or 1)),
        pitch_length_m=plen,
        pitch_width_m=pwid,
        force_recompute=True,
        manual_points=body.manual_points,
    )
    return {k: val for k, val in cal.items() if k != "keyframes"}


@app.get("/api/videos/{vid}/heatmap.png")
def heatmap(vid: str, team: str | None = None, tid: int | None = None):
    v = _get_video_row(vid)
    if tid is not None:
        rows = q(
            "SELECT (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=? AND tid=?",
            (vid, tid),
        )
    elif team:
        rows = q(
            "SELECT (d.x1+d.x2)/2.0 cx, d.y2 cy FROM dets d JOIN tracks t ON d.vid=t.vid AND d.tid=t.tid "
            "WHERE d.vid=? AND t.team=?",
            (vid, team),
        )
    else:
        rows = q("SELECT (x1+x2)/2.0 cx, y2 cy FROM dets WHERE vid=?", (vid,))
    g = np.zeros((72, 128), np.float32)
    if rows:
        a = np.array([[r["cx"], r["cy"]] for r in rows], dtype=np.float32)
        np.add.at(
            g,
            (
                np.clip(a[:, 1] / max(v["height"], 1) * 72, 0, 71).astype(int),
                np.clip(a[:, 0] / max(v["width"], 1) * 128, 0, 127).astype(int),
            ),
            1,
        )
    g = cv2.GaussianBlur(g, (0, 0), 2)
    if g.max() > 0:
        g /= g.max()
    u8 = cv2.resize((g * 255).astype(np.uint8), (640, max(64, int(640 * v["height"] / max(v["width"], 1)))))
    col = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    alpha = np.clip(u8.astype(int) * 1.3, 0, 200).astype(np.uint8)
    png = cv2.imencode(".png", cv2.merge([col[..., 0], col[..., 1], col[..., 2], alpha]))[1]
    return Response(png.tobytes(), media_type="image/png")


@app.get("/api/videos/{vid}/report")
def report(vid: str, format: str = "json"):
    v = _get_video_row(vid)
    summary = get_summary(vid) or {}
    tracks_rows = q("SELECT tid, cls, role, team, team_conf, first_t, last_t, n, max_conf, avg_conf FROM tracks WHERE vid=? ORDER BY n DESC", (vid,))
    if format == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["tid", "cls", "role", "team", "team_conf", "first_t", "last_t", "n", "max_conf", "avg_conf"])
        writer.writeheader()
        writer.writerows(tracks_rows)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=sportiq_{v['sport']}_{vid}_report.csv"},
        )
    return JSONResponse(
        content={"video": _sanitize(v), "summary": summary, "tracks": tracks_rows},
        headers={"Content-Disposition": f"attachment; filename=sportiq_{v['sport']}_{vid}_report.json"},
    )


# Serve built React SPA when present (production / Render single-container mode)
_DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404, "Not found")
        candidate = _DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_DIST_DIR / "index.html")
