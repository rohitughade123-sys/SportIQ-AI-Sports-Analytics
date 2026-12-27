# SportIQ AI — Multi-Sport Performance & Tactical Intelligence

SportIQ AI is a computer-vision sports analytics platform built for **Football (Soccer)** and **Tennis**, combining object detection, multi-object tracking, perspective pitch calibration, continuous Gaussian KDE heatmaps, rolling-window formation estimation, and synchronized broadcast tactical overlays.

## Live Demo

**[https://sportiq-portfolio.onrender.com](https://sportiq-portfolio.onrender.com)**

> The hosted Render version is **demo-only** and runs preloaded Football and Tennis demos (Pexels-licensed footage). Video uploads, deletion, recalibration, and live GPU/CPU processing are available when running SportIQ AI locally.

---

## Screenshots

> All screenshots below are captured directly from the running SportIQ AI interface.

### Football — Live Video Playback & Synchronized Tactical Mini-Map
Real-time `YOLO11s` + `BoT-SORT` player tracking synchronized with the top-down FIFA `105×68 m` tactical mini-map overlay (permanent blue/yellow team dots, selected player `#1` highlight & stats, live active counts).

![Football Live Video Playback with Tactical Mini-Map](docs/screenshots/football-live-playback-minimap.png)

### Football — Smooth Team Density Heatmap (Gaussian KDE)
Time-weighted continuous occupancy heatmap projected onto calibrated FIFA `105×68 m` pitch coordinates with defensive/attacking tactical lines and full pitch markings.

![Football Team A Smooth Gaussian KDE Heatmap](docs/screenshots/football-team-heatmap.png)

### Football — Player Heatmap Comparison & Team Shape
Side-by-side dual Gaussian KDE heatmaps comparing individual players (`#1` vs `#5`), team width/depth/lines, honest ball-proximity root-cause status, and top-10 distance leaderboard.

![Football Compare Players Heatmaps and Team Shape](docs/screenshots/football-compare-heatmaps.png)

### Football — Player Performance Breakdown & Head-to-Head Comparison
Individual estimated distance (`m`), speed (`km/h`), high-intensity running, sprints, accel/decel events, smoothed speed timeline, movement-zone distribution, and sortable tracked-player table.

![Football Player Performance Breakdown and Charts](docs/screenshots/football-player-analytics.png)

### Tennis — Live Video Playback & Court-Actor Tracking
`ByteTrack` multi-object tracking across the wide-court broadcast view with persistent player and court-actor IDs.

![Tennis Live Video Playback with Court-Actor Tracking](docs/screenshots/tennis-live-playback-tracking.png)

### Tennis — Rally Segmentation, Ball Tracking & Bounce Timeline
Wide-court rally coverage, hybrid `YOLO11s` + motion ball detections, estimated 2D bounce jump cards, honest monocular limitations banner, and interactive event timeline.

![Tennis Analytics Dashboard](docs/screenshots/tennis-dashboard.png)

---

## Key Capabilities

### Football (Soccer) Analytics
- **Detection & Panning-Camera Tracking:** `YOLO11s` player and ball detection paired with `BoT-SORT` and Sparse Optical Flow Global Motion Compensation (`gmc_method: sparseOptFlow`) with FPS-scaled occlusion buffers.
- **Automated Team Identification:** Unsupervised CIELAB K-Means jersey clustering (`Team A`, `Team B`, `official_gk`, and `unknown`) with fixed per-track team assignments.
- **Perspective Pitch Calibration (`105×68 m` FIFA standard):** Automated per-keyframe homography estimation using visible touchlines, halfway line, and 9.15 m centre circle (with user-editable pitch length/width override and confidence reporting).
- **Real-World Physical Metrics (Estimated):** Distance (`m`), distance/min (`m/min`), smoothed average & p95 peak speed (`km/h`), high-intensity running, sprint counts, accel/decel events, movement-zone breakdowns, team width/depth, defensive/attacking lines, and nearest-teammate spacing.
- **Continuous Gaussian KDE Heatmaps:** Time-weighted (`dt`) smooth density heatmaps rendered on a high-resolution `<canvas>` beneath accurate white FIFA pitch markings (including corner arcs, penalty spots, penalty arcs, and goals). Supports **Team A**, **Team B**, **Individual Player**, and **side-by-side Player Comparison**.
- **Live Synchronized Tactical Mini-Map Overlay:** Overlaid inside a corner of the video player and locked directly to `video.currentTime * fps` via `requestAnimationFrame`:
  - Permanent fixed colors: **Blue = Team A**, **Yellow = Team B**, **Bright Red = Ball**.
  - Controlled short-gap track retention (`<= 6` frames) to eliminate occlusion blinking without fabricating positions outside a track's lifetime.
  - Click-to-select player interaction with steady selection ring, `#ID` label, recent movement trail, speed (`km/h`), and distance (`m`).
  - Rolling-window estimated formation detection (`4-3-3`, `4-2-3-1`, `4-4-2`, `3-5-2`, `3-4-3`, `5-3-2`, `4-1-4-1`, etc.) with temporal mode smoothing to prevent random flickering and honest `Unclear` fallback when `<7` outfield players are reliably visible.
- **Honest Ball-Proximity Reporting:** Filters off-pitch sideline false positives before computing ball proximity. When genuine on-pitch ball detections are insufficient on wide broadcast footage, SportIQ explicitly reports the root cause instead of fabricating possession percentages.

### Tennis Analytics
- **Wide-Court Rally Segmentation:** Automatically separates active wide-court rally segments from close-ups and replays.
- **Court-Actor Tracking:** `ByteTrack` tracking tuned for fixed broadcast camera angles.
- **Hybrid Ball Tracking:** Combines `YOLO11s` detections with a temporal optic-yellow HSV motion detector.
- **Bounce Candidate Detection:** 2D vertical trajectory-reversal detector with timeline click-to-jump navigation.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend API** | Python 3.10+, FastAPI, Uvicorn, Pydantic |
| **Database** | SQLite (WAL mode) |
| **Computer Vision** | PyTorch, Ultralytics `YOLO11s`, OpenCV, `BoT-SORT` (SparseOptFlow GMC), `ByteTrack`, NumPy |
| **Frontend UI** | React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons |

---

## Architecture Overview

```text
Video Upload / Local Demo
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  FastAPI Backend (backend/main.py)                       │
│  ├─ core/video.py        Sequential OpenCV + HSV cuts    │
│  ├─ core/tracker.py      FPS-aware BoT-SORT / ByteTrack  │
│  ├─ sports/football/                                     │
│  │   ├─ pipeline.py      YOLO11s + GMC + CIELAB teams    │
│  │   ├─ calibration.py   Per-keyframe 105×68m homography │
│  │   └─ analytics.py     Real-world metrics, KDE, form.  │
│  └─ sports/tennis/                                       │
│      └─ pipeline.py      Rallies + hybrid ball + bounce  │
└───────────────────┬──────────────────────────────────────┘
                    │ SQLite (WAL) + JSON calibration cache
                    ▼
┌──────────────────────────────────────────────────────────┐
│  React + TypeScript Dashboard (frontend/src/)            │
│  ├─ App.tsx                   Player, canvas, rAF sync   │
│  ├─ TacticalMiniMapOverlay    Corner live formation map  │
│  ├─ PitchMapSVG               Smooth Gaussian KDE pitch  │
│  ├─ FootballDashboard         Metrics, compare, tables   │
│  └─ TennisDashboard           Rallies, ball, bounces     │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```text
sportiq-ai/
├── backend/
│   ├── core/
│   │   ├── __init__.py
│   │   ├── tracker.py           # YOLO weights resolver & tracker YAML configs
│   │   └── video.py             # Video reader, FFmpeg helper, shot detection
│   ├── sports/
│   │   ├── __init__.py
│   │   ├── football/
│   │   │   ├── analytics.py     # Real-world stats, KDE weights, formation estimator
│   │   │   ├── calibration.py   # Per-keyframe FIFA homography calibration
│   │   │   └── pipeline.py      # Detection, BoT-SORT, CIELAB team clustering
│   │   └── tennis/
│   │       └── pipeline.py      # Rally segmentation, hybrid ball & bounce tracker
│   ├── tests/
│   │   └── test_sportiq.py      # Unit & API tests
│   ├── db.py                    # SQLite WAL schema & helpers
│   ├── main.py                  # FastAPI entry point & REST endpoints
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── football/
│   │   │   │   ├── FootballDashboard.tsx
│   │   │   │   ├── PitchMapSVG.tsx
│   │   │   │   └── TacticalMiniMapOverlay.tsx
│   │   │   └── tennis/
│   │   │       └── TennisDashboard.tsx
│   │   ├── api.ts
│   │   ├── App.tsx
│   │   ├── index.css
│   │   └── main.tsx
│   ├── package.json
│   ├── tailwind.config.js
│   ├── tsconfig.json
│   └── vite.config.ts
├── .env.example
├── .gitignore
├── README.md
└── run.bat
```

---

## Local Setup & Execution

### 1. Backend
```bash
cd backend
python -m venv ../.venv
# Windows: ..\.venv\Scripts\activate
# macOS/Linux: source ../.venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8001
```
Optional: copy `.env.example` to `.env` to point `YOLO_WEIGHTS` at an existing `yolo11s.pt` file (otherwise Ultralytics resolves/downloads `yolo11s.pt` on first run).

### 2. Frontend
```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5174
```

Or on Windows after installing dependencies:
```bat
run.bat
```

- **Frontend:** `http://127.0.0.1:5174/`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8001/docs`

### 3. Tests & Production Build
```bash
# Backend unit & API tests
pytest backend/tests/test_sportiq.py -v

# Frontend production build
cd frontend && npm run build
```

---

## Known Limitations & Honest Metric Notes
- **Estimated Real-World Units:** Football distances (`m`) and speeds (`km/h`) are projected from ground-contact foot coordinates into an assumed FIFA `105×68 m` pitch using automated per-keyframe homography. These are approximate computer-vision estimates, not official GPS/optical tracking measurements.
- **Estimated Formations:** Rolling-window formations are inferred from currently visible outfield tracks (excluding detected non-playing staff and isolated goalkeepers). Because broadcast cameras pan and crop the pitch, partial visibility can temporarily produce fragmented track counts or `Unclear` estimates.
- **Wide-Broadcast Ball Visibility:** Small distant footballs can be missed by general-purpose `YOLO11s` detectors. SportIQ filters out sideline false positives and honestly reports insufficient on-pitch ball detections rather than inventing possession statistics.
- **Media & Privacy:** Local databases, uploads, crops, model weights, and source/demo videos are excluded via `.gitignore` and are not redistributed in this repository.
