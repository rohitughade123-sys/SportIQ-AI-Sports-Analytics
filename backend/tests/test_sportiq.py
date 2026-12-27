"""Automated tests for SportIQ AI (Football & Tennis only)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from fastapi.testclient import TestClient

from main import app
from sports.football.pipeline import cluster_teams_lab
from sports.tennis.pipeline import detect_bounces


def test_health_and_supported_sports():
    c = TestClient(app)
    r = c.get("/api/health")
    assert r.status_code == 200
    assert r.json()["sports"] == ["football", "tennis"]


def test_rejects_unsupported_sport_upload():
    c = TestClient(app)
    r = c.post("/api/videos", data={"sport": "basketball"}, files={"file": ("x.mp4", b"000")})
    assert r.status_code == 400
    r2 = c.get("/api/videos?sport=basketball")
    assert r2.status_code == 400


def test_404_on_missing_video():
    c = TestClient(app)
    assert c.get("/api/videos/missing99").status_code == 404
    assert c.get("/api/videos/missing99/analytics").status_code == 404


def test_lab_team_clustering_separates_white_vs_dark():
    samples = {
        1: [np.array([230.0, 128.0, 128.0], dtype=np.float32)] * 4,
        2: [np.array([220.0, 129.0, 127.0], dtype=np.float32)] * 4,
        3: [np.array([35.0, 128.0, 128.0], dtype=np.float32)] * 4,
        4: [np.array([42.0, 127.0, 129.0], dtype=np.float32)] * 4,
    }
    tm, _ = cluster_teams_lab(samples)
    assert tm[1][0] == tm[2][0] == "team_a"
    assert tm[3][0] == tm[4][0] == "team_b"


def test_tennis_bounce_detection_on_parabolic_arc():
    # Downward (+y) then upward (-y) bounce at frame 6
    pts = [
        (0, 0.0, 100.0, 100.0),
        (1, 0.03, 104.0, 112.0),
        (2, 0.06, 108.0, 126.0),
        (3, 0.10, 112.0, 142.0),
        (4, 0.13, 116.0, 160.0),
        (5, 0.16, 120.0, 144.0),
        (6, 0.20, 124.0, 130.0),
        (7, 0.23, 128.0, 118.0),
    ]
    wide = set(range(10))
    bounces = detect_bounces(pts, fps=30.0, wide_frames=wide)
    assert len(bounces) >= 1
    assert bounces[0]["frame"] == 4


def test_football_tactical_frames_bounds_and_counts():
    c = TestClient(app)
    r = c.get("/api/videos/demofoot/football/tactical-frames")
    if r.status_code == 404:
        return  # skip if demo db not present
    assert r.status_code == 200
    d = r.json()
    plen = d["pitch_length_m"]
    pwid = d["pitch_width_m"]
    assert plen > 0 and pwid > 0
    assert d["frames"], "Expected calibrated per-frame player positions"
    assert d["avg_active_per_frame"]["total"] < d["unique_counts"]["team_a"] + d["unique_counts"]["team_b"]
    for _fi, plist in list(d["frames"].items())[:30]:
        for _tid, team_code, xm, ym in plist:
            assert team_code in (0, 1)
            assert 0.0 <= xm <= plen
            assert 0.0 <= ym <= pwid
    for _fi, bp in d["ball_frames"].items():
        assert 0.0 <= bp[0] <= plen
        assert 0.0 <= bp[1] <= pwid
    assert d["ball_stats"]["off_pitch_rejected"] >= 100


def test_tactical_frames_rejects_tennis():
    c = TestClient(app)
    r = c.get("/api/videos/demotennis/football/tactical-frames")
    assert r.status_code in (400, 404)
