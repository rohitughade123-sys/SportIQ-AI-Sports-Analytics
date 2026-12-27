"""Build a scrubbed, personal-data-free demo_bundle.tar.gz containing ONLY curated public demos."""
from __future__ import annotations

import hashlib
import shutil
import sqlite3
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SRC_DB = DATA / "sportiq.db"
OUT_DIR = DATA / "demo_bundle"
OUT_TAR = DATA / "demo_bundle.tar.gz"


def export_bundle() -> None:
    if not SRC_DB.exists():
        raise FileNotFoundError(f"Source DB not found: {SRC_DB}")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    (OUT_DIR / "videos").mkdir(parents=True)
    (OUT_DIR / "calibration").mkdir(parents=True)

    dst_db = OUT_DIR / "sportiq.db"
    shutil.copy2(SRC_DB, dst_db)

    conn = sqlite3.connect(str(dst_db))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Keep ONLY is_demo=1 videos and scrub every non-demo record from all tables
    demo_rows = cur.execute("SELECT id, name, sport, path FROM videos WHERE is_demo=1").fetchall()
    demo_ids = [r["id"] for r in demo_rows]
    if not demo_ids:
        raise RuntimeError("No is_demo=1 rows found in sportiq.db")

    placeholders = ",".join("?" for _ in demo_ids)
    cur.execute(f"DELETE FROM videos WHERE id NOT IN ({placeholders})", demo_ids)
    for tbl in ("jobs", "dets", "tracks", "ball_tracks", "events", "summaries"):
        cur.execute(f"DELETE FROM {tbl} WHERE vid NOT IN ({placeholders})", demo_ids)

    # Copy ONLY the curated demo video files and calibration JSONs, rewriting paths to relative Linux paths
    for r in demo_rows:
        vid = r["id"]
        src_p = Path(r["path"])
        if not src_p.exists():
            raise FileNotFoundError(f"Missing demo video file: {src_p}")
        dst_p = OUT_DIR / "videos" / src_p.name
        shutil.copy2(src_p, dst_p)
        cur.execute("UPDATE videos SET path=? WHERE id=?", (f"/app/data/videos/{src_p.name}", vid))

        cal_src = DATA / "calibration" / f"{vid}.json"
        if cal_src.exists():
            shutil.copy2(cal_src, OUT_DIR / "calibration" / cal_src.name)

    conn.commit()
    cur.execute("VACUUM")
    remaining = cur.execute("SELECT id, sport, is_demo, path FROM videos").fetchall()
    conn.close()

    with tarfile.open(OUT_TAR, "w:gz") as tf:
        for item in sorted(OUT_DIR.rglob("*")):
            if item.is_file():
                arcname = item.relative_to(OUT_DIR).as_posix()
                tf.add(item, arcname=arcname)

    sha = hashlib.sha256(OUT_TAR.read_bytes()).hexdigest()
    size_mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(f"Exported demos: {[dict(r) for r in remaining]}")
    print(f"Bundle: {OUT_TAR} ({size_mb:.2f} MB)")
    print(f"SHA-256: {sha}")


if __name__ == "__main__":
    export_bundle()
