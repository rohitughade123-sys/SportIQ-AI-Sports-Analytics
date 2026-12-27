"""SportIQ AI — SQLite WAL persistence layer (Football & Tennis only)."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

VALID_SPORTS = ("football", "tennis")

DATA = Path(os.environ.get("SPORTIQ_DATA", str(Path(__file__).resolve().parent.parent / "data")))
for _sub in ("videos", "annotated", "crops", "models", "demos"):
    (DATA / _sub).mkdir(parents=True, exist_ok=True)

DB = DATA / "sportiq.db"


def connect() -> sqlite3.Connection:
    c = sqlite3.connect(DB, timeout=30.0, check_same_thread=False)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("PRAGMA synchronous=NORMAL")
    c.execute("PRAGMA busy_timeout=30000")
    return c


def q(sql: str, args=(), many=None) -> list[dict]:
    c = connect()
    try:
        if many is not None:
            c.executemany(sql, many)
            rows = []
        else:
            rows = [dict(r) for r in c.execute(sql, args).fetchall()]
        c.commit()
        return rows
    finally:
        c.close()


def init_db():
    q(
        "CREATE TABLE IF NOT EXISTS videos("
        "id TEXT PRIMARY KEY, name TEXT, sport TEXT CHECK(sport IN ('football','tennis')), "
        "path TEXT, fps REAL, width INT, height INT, frames INT, duration REAL, "
        "status TEXT, progress REAL DEFAULT 0, error TEXT, device TEXT, "
        "is_demo INT DEFAULT 0, owner_session TEXT, created_at REAL)"
    )
    q(
        "CREATE TABLE IF NOT EXISTS jobs("
        "vid TEXT, state TEXT, progress REAL DEFAULT 0, stage TEXT, error TEXT, "
        "meta TEXT, updated_at REAL, PRIMARY KEY(vid))"
    )
    q(
        "CREATE TABLE IF NOT EXISTS dets("
        "vid TEXT, frame INT, t REAL, tid INT, cls TEXT, conf REAL, "
        "x1 REAL, y1 REAL, x2 REAL, y2 REAL)"
    )
    q("CREATE INDEX IF NOT EXISTS i_dets_vt ON dets(vid, tid)")
    q("CREATE INDEX IF NOT EXISTS i_dets_vf ON dets(vid, frame)")

    q(
        "CREATE TABLE IF NOT EXISTS tracks("
        "vid TEXT, tid INT, cls TEXT, role TEXT, team TEXT, team_conf REAL, "
        "first_frame INT, last_frame INT, first_t REAL, last_t REAL, n INT, "
        "max_conf REAL, avg_conf REAL, max_w REAL, max_h REAL, "
        "PRIMARY KEY(vid, tid))"
    )
    q(
        "CREATE TABLE IF NOT EXISTS ball_tracks("
        "vid TEXT, frame INT, t REAL, x REAL, y REAL, conf REAL, "
        "source TEXT, interpolated INT DEFAULT 0, PRIMARY KEY(vid, frame))"
    )
    q(
        "CREATE TABLE IF NOT EXISTS events("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, vid TEXT, t REAL, frame INT, "
        "kind TEXT, label TEXT, tier TEXT, conf REAL, meta TEXT)"
    )
    q("CREATE INDEX IF NOT EXISTS i_events_v ON events(vid, t)")

    q(
        "CREATE TABLE IF NOT EXISTS summaries("
        "vid TEXT PRIMARY KEY, sport TEXT, data TEXT, updated_at REAL)"
    )

    q("UPDATE videos SET status='failed', error='Interrupted by server restart' WHERE status='processing'")
    q("UPDATE jobs SET state='failed', error='Interrupted by server restart', updated_at=? WHERE state='running'", (time.time(),))


def set_job(vid: str, state: str, progress: float = 0.0, stage: str = "", error: str | None = None, meta: dict | None = None):
    q(
        "INSERT INTO jobs(vid, state, progress, stage, error, meta, updated_at) "
        "VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(vid) DO UPDATE SET "
        "state=excluded.state, progress=excluded.progress, stage=excluded.stage, "
        "error=excluded.error, meta=COALESCE(excluded.meta, jobs.meta), updated_at=excluded.updated_at",
        (vid, state, float(progress), stage, error, json.dumps(meta) if meta is not None else None, time.time()),
    )


def clear_video_results(vid: str):
    for tbl in ("dets", "tracks", "ball_tracks", "events", "summaries"):
        q(f"DELETE FROM {tbl} WHERE vid=?", (vid,))
    for p in (DATA / "crops").glob(f"{vid}_*"):
        p.unlink(missing_ok=True)
    ann = DATA / "annotated" / f"{vid}.mp4"
    ann.unlink(missing_ok=True)


def delete_video_completely(vid: str):
    rows = q("SELECT path FROM videos WHERE id=?", (vid,))
    src = Path(rows[0]["path"]) if rows and rows[0].get("path") else None
    clear_video_results(vid)
    q("DELETE FROM jobs WHERE vid=?", (vid,))
    q("DELETE FROM videos WHERE id=?", (vid,))
    if src and src.exists():
        src.unlink(missing_ok=True)


def save_summary(vid: str, sport: str, data: dict):
    q(
        "INSERT INTO summaries(vid, sport, data, updated_at) VALUES(?,?,?,?) "
        "ON CONFLICT(vid) DO UPDATE SET sport=excluded.sport, data=excluded.data, updated_at=excluded.updated_at",
        (vid, sport, json.dumps(data), time.time()),
    )


def get_summary(vid: str) -> dict | None:
    rows = q("SELECT data FROM summaries WHERE vid=?", (vid,))
    if not rows:
        return None
    try:
        return json.loads(rows[0]["data"])
    except Exception:
        return None
