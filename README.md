<div align="center">

<br />

# ⚽ PITCHVISION AI
### **Obsidian & Champagne Gold — Football Spatial Intelligence Platform**

*Transform broadcast football footage into sub-meter `105 × 68 m` pitch coordinates, real-time 2D tactical radar, interactive coach tactics boards, heatmaps, and zero-hallucination Vietnamese/English AI reports.*

<br />

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React-19%20%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Vite 8](https://img.shields.io/badge/Vite-8.4-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev/)
[![Playwright E2E](https://img.shields.io/badge/Playwright-E2E%20Verified-2EAD33?style=for-the-badge&logo=playwright&logoColor=white)](https://playwright.dev/)

[![PnLCalib MAE](https://img.shields.io/badge/PnLCalib%20Pitch%20MAE-0.55--0.83%20m-D7BC8B?style=flat-square)](docs/REVIEW_REPORT.md)
[![Team Accuracy](https://img.shields.io/badge/SigLIP%20Team%20Acc-90.6%25-9DBED6?style=flat-square)](docs/TASK_REPORT.md)
[![Ball MAE](https://img.shields.io/badge/Ball%20Pitch%20MAE-0.67%20m-A8BCA5?style=flat-square)](docs/TASK_REPORT.md)
[![Peak VRAM](https://img.shields.io/badge/RTX%203050%20Peak%20VRAM-1.46%20GB-D99A9A?style=flat-square)](docs/TASK_REPORT.md)
[![Tests](https://img.shields.io/badge/Automated%20Tests-570%2B%20Passing-22C55E?style=flat-square)](docs/PROJECT_STATE.md)

<br />

<img src="docs/images/01-hero-landing.png" alt="PitchVision AI — Luxury Obsidian & Champagne Gold Landing Page" width="100%" />

</div>

---

## ✨ Visual Tour — Luxury Editorial UI & 7-View Tactical Workspace

> Designed with an **Obsidian (`#090A0C`) & Champagne Gold (`#D7BC8B`)** aesthetic, zero external font/CDN bloat, 60 FPS animations, and 100% real-data grounding.

<table>
  <tr>
    <td width="50%">
      <img src="docs/images/03-technology-bento.png" alt="Bento Architecture Showcase" width="100%" />
      <p align="center"><b>01 · Asymmetric Bento Technology Grid</b><br/><sub>5-layer CV & Spatial Intelligence architecture with verified SoccerNet GSR metrics</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/04-tactics-board.png" alt="Interactive Coach Tactics Board" width="100%" />
      <p align="center"><b>02 · Interactive Coach Tactics Board (105 × 68 m)</b><br/><sub>Real PnLCalib coordinates synced to video + drag-and-drop simulation, Pass/Run/Zone drawing & PNG export</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/images/05-player-intelligence.png" alt="Player Intelligence & Heatmaps" width="100%" />
      <p align="center"><b>03 · Player Intelligence & Individual Heatmaps</b><br/><sub>Sortable workload table (distance, top speed, sprints) + per-track 12 × 8 FIFA pitch heatmaps</sub></p>
    </td>
    <td width="50%">
      <img src="docs/images/06-ai-analyst.png" alt="Plain-Vietnamese AI Football Analyst" width="100%" />
      <p align="center"><b>04 · Zero-Hallucination AI Football Analyst (VI / EN)</b><br/><sub>Plain, natural Vietnamese reports & grounded Q&A with strict refusal on unsupported metrics (xG, offside, formations)</sub></p>
    </td>
  </tr>
</table>

<details>
<summary><b>🎬 Xem thêm ảnh Interactive 3D Pitch & Scroll Storytelling</b></summary>
<br/>
<img src="docs/images/02-interactive-3d-pitch.png" alt="Interactive 3D Football Pitch" width="100%" />
</details>

---

## 🧠 End-to-End Architecture

```mermaid
flowchart LR
    V["🎥 Broadcast Video<br/>(1080p · Main Camera)"] --> CV["⚡ GPU CV Pipeline (FP16)<br/>YOLOv8x Batch-8 · ByteTrack + CMC<br/>SigLIP PCA/KMeans · Ball ROI + Batched Slicer"]
    CV --> CAL["📐 3D Pitch Calibration<br/>PnLCalib (SV_kp + SV_lines)<br/>+ LK Optical-Flow Bridging"]
    CAL --> DE["🧹 Data Engine<br/>Role-Flicker Resolution<br/>12.5 m/s Outlier Gate · EMA"]
    DE --> AN["📊 Tactical Analytics<br/>Heatmaps · Voronoi Space · Team Lines<br/>Proximity Possession · Physical-Gated Events"]
    AN --> API["🚀 FastAPI + SQLite WAL<br/>Warm VRAM Cache · Live Progress<br/>/overlay-frames · /timeline · /source-video"]
    API --> AI["🤖 Grounded AI Analyst<br/>Plain Vietnamese / English Reports<br/>Zero-Hallucination Evidence Q&A"]
    API --> UI["✨ Luxury React 19 Workspace<br/>Live Under-Feet Coordinates · 60 FPS Radar 2D<br/>Interactive Coach Tactics Board · PNG/JSON Export"]
```

---

## 🎯 Core Capabilities

| Module | What PitchVision AI Delivers |
| :--- | :--- |
| **🎥 Match Studio** | Native H.264 broadcast playback with **60 FPS synchronized under-feet `(x, y)` coordinate `<canvas>` overlay**, custom speed (`0.5× / 1× / 2×`), fullscreen, **live SVG 2D Radar** right beside the video, clickable **Evidence Timeline**, and event-to-video seeking. |
| **📋 Coach Tactics Board** | Automatically drops all tracked players (`#track_id`) and the ball into exact **FIFA `105 × 68 m`** coordinates at any timestamp. Includes drag-and-drop *"what-if"* simulation, **Pass / Run / Dribble / Shot / Line / Freehand / Zone** drawing tools, Pitch View (`Full / Left / Right`), real data underlays, **`↺ Khôi phục tọa độ Video`**, and **`Export PNG ↓`**. |
| **🔥 Spatial & Player Analytics** | Aggregated **Team 0 / Team 1 / Player Heatmaps**, **Voronoi spatial share**, **Team Shape** (length, width, convex hull), **Team Lines**, proximity possession, and physical-gated candidate **Pass / Turnover** events (`<= 40 m/s`, `>= 1.5 m`). |
| **🤖 Plain-Vietnamese AI Analyst** | Deterministic, evidence-backed tactical reports & interactive Q&A in natural Vietnamese & English — **strictly refusing** unsupported claims (`xG`, `xA`, offside, fixed formations, referee decisions, 90-min extrapolations, or real player identities). |
| **⚡ GPU-Optimized Single-Pass Upload** | In-process warm VRAM caching (`ModelBundle + PnLCalib + FastTeamClassifier`), `batch=8` FP16 player detection, 14-keyframe Pass-1 team fit (`4.18 s`), batched ball slicer, and `1.46 GB` peak VRAM — runs smoothly on a **6 GB laptop GPU (RTX 3050)**! |

---

## 📊 Verified Real-GPU Benchmarks (RTX 3050 6 GB Laptop GPU)

> All metrics below were measured on real **SoccerNet SN-GSR-2024** `1920 × 1080 @ 25 fps` (`30 s`, `750 frames`) Main Broadcast footage against official ground-truth annotations — **zero synthetic/fabricated numbers**.

### 1. 5-Clip `PnLCalib` Ground-Truth Accuracy (`benchmarks/gsr_ground_truth_eval_pnlcalib.json`)

| Clip (`30 s · 1080p`) | Scenario | Raw Pitch MAE | Cleaned Pitch MAE | P90 Error | Valid Calib % | Out-of-Pitch % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SNGS-060`** | Kick-off (Demo) | `0.645 m` | **`0.552 m`** | `1.37 m` | `99.87%` | `0.02%` |
| **`SNGS-097`** | Shots on target (Demo) | `0.662 m` | **`0.560 m`** | `1.38 m` | `100.00%` | `0.03%` |
| **`SNGS-187`** | Corner (Demo) | `0.711 m` | **`0.637 m`** | `1.22 m` | `94.53%` | `0.15%` |
| **`SNGS-078`** | Clearance (Demo) | `0.795 m` | **`0.706 m`** | `1.46 m` | `99.87%` | `0.12%` |
| **`SNGS-040`** | Corner · Harsh Shadow (Challenge) | `0.946 m` | **`0.832 m`** | `1.77 m` | `100.00%` | `0.63%` |

### 2. Upload Pipeline Optimization (`TASK-P15-12` — `SNGS-060`, `30 s · 1080p`)

| Metric | Initial Baseline | `TASK-P15-11` (`batch=8`) | **`TASK-P15-12` (Current)** |
| :--- | :---: | :---: | :---: |
| Warm Wall-Clock Time | `6 – 9 min` | `121.6 s` | **`91.98 s`** (`Pass 1 = 4.18 s`) |
| Pitch MAE (SN-GSR-2024) | `5.15 m` *(YOLO)* | `0.684 m` | **`0.684 m`** |
| Team Classification Accuracy | `~82%` | `90.40%` | **`90.64%`** |
| Observed Ball Pitch MAE | `> 10 m` | `0.671 m` | **`0.666 m`** |
| Peak Torch VRAM | `2,029 MB` | `2,029 MB` | **`1,461.2 MB`** (`-28%`) |

---

## 🚀 Quickstart

### Prerequisites
- **Python `3.11+`** & **`uv`** (CUDA 12.x GPU recommended; runs on CPU for tests/API)
- **Node.js `20+`** & **`npm`**
- Local model weights placed outside Git under `models/` (see [`configs/models.yaml`](configs/models.yaml) & `scripts/download_models.py`)

### 1. Install Dependencies
```powershell
# Backend Python environment
uv venv .venv --python 3.11
uv pip install -r pyproject.toml   # or: uv sync

# Frontend dependencies
cd frontend
npm install
cd ..
```

### 2. One-Command Launch (Windows PowerShell)
```powershell
.\scripts\start_pitchvision.ps1
```
Or start Backend & Frontend separately:
```powershell
# Terminal 1 — FastAPI Backend (http://127.0.0.1:8000)
.\.venv\Scripts\python scripts/run_api.py --seed --host 127.0.0.1 --port 8000

# Terminal 2 — React Luxury UI (http://127.0.0.1:5173)
cd frontend
npm run dev
```

### 3. Docker Compose
```bash
docker compose up --build
```
- **Web Dashboard:** `http://127.0.0.1:5173` (or `http://127.0.0.1:8080` in Docker)
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Run Automated Verification Suites
```powershell
# Backend unit, API, AI Analyst & calibration tests
.\.venv\Scripts\python -m pytest tests/ -q -p no:cacheprovider

# Frontend TypeScript build + Playwright E2E
cd frontend
npm run build
npm test
```

---

## 📁 Project Structure

```text
PitchVision-AI/
├── backend/
│   ├── cv/
│   │   ├── pipeline/        # Unified single-pass/batched FP16 streaming pipeline
│   │   ├── calibration/     # PnLCalib adapter, homography validation & LK temporal bridging
│   │   ├── tracking/        # ByteTrack + sparse optical-flow CMC + scene-cut reset
│   │   ├── team/            # Torso cropper, FastTeamClassifier (SigLIP + PCA/KMeans), voting
│   │   ├── ball/            # Adaptive ROI tracker + batched 640×640 fullscan slicer
│   │   └── evaluation/      # SoccerNet SN-GSR-2024 ground-truth evaluator
│   ├── data_engine/         # Canonical loader, role-flicker normalization, outlier gate & EMA
│   ├── analytics/           # Player workload, team shape, Voronoi, team lines, physical-gated events
│   ├── visualization/       # 105×68m radar renderer (H.264) & strict match_report.json builder
│   ├── ai/                  # Zero-hallucination evidence extractor & VI/EN football analyst
│   └── app/                 # FastAPI server, SQLite WAL storage & warm GPU upload worker
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── landing/     # 8-section Obsidian & Champagne Gold cinematic landing page
│   │   │   ├── StudioVideoPlayer.tsx   # H.264 broadcast video + 60 FPS under-feet canvas overlay
│   │   │   ├── TacticsBoard.tsx        # Interactive 105×68m Coach Tactics Board + PNG export
│   │   │   ├── FifaPitchSvg.tsx        # Live 2D Radar + Team/Player Heatmaps + Team Lines
│   │   │   ├── AnalystPanel.tsx        # Plain-Vietnamese / English AI Reports & Grounded Q&A
│   │   │   └── UploadPanel.tsx         # Drag-and-drop .mp4 upload + live progress stepper
│   │   └── api/             # Typed FastAPI client & strict match_report.json schema validator
│   └── e2e/                 # Playwright end-to-end test suite
├── scripts/                 # Seeder, launcher, benchmark & dataset preparation CLIs
├── tests/                   # 570+ pytest unit, integration & GPU inference tests
├── configs/                 # Pinned model provenance & pipeline configuration
└── docs/                    # Architecture, benchmarks, cleanup & review reports
```

---

## 🛡️ Honesty, Scope & Third-Party Licenses

- **Zero-Hallucination Scope:** All metrics strictly describe the observed video window. Track IDs (`#ID`) are automatic tracker IDs, not official player identities; proximity possession and candidate passes/turnovers are geometric estimates from pitch coordinates; `xG`, `xA`, offside, fixed formations, and referee calls are explicitly refused.
- **Data & Weights Excluded from Git:** Video files (`*.mp4`), model weights (`*.pt`, `*.safetensors`, `models/`), local SQLite databases, and secrets are strictly kept outside Git.
- **Third-Party Obligations:** PitchVision AI integrates/references upstream components with distinct licenses (including `GPL-2.0-or-later` `PnLCalib`, `CC BY 4.0` `SV_kp`/`SV_lines` weights, `Apache-2.0` SigLIP, Roboflow Sports models, and research-only SoccerNet SN-GSR-2024 footage). No single whole-project license is claimed while third-party scopes apply — see [`docs/THIRD_PARTY_LICENSES.md`](docs/THIRD_PARTY_LICENSES.md) and [`datasets/ATTRIBUTION.md`](datasets/ATTRIBUTION.md) for full details.

---

<div align="center">
  <sub>Built with precision · <b>PitchVision AI</b> · Obsidian & Champagne Gold Edition</sub>
</div>
