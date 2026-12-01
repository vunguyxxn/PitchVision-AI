# Project state — ALL 15/15 PHASES DONE (`TASK-P15-01` Capstone Verified)

Updated 2026-12-01 (Asia/Bangkok). **All Phases 01–15 DONE.** Completed Phase 12 `.mp4` upload + live progress polling UI (`frontend/src/components/UploadPanel.tsx`), verified live FastAPI ↔ 5-match `PnLCalib` E2E, created one-command launcher (`scripts/start_pitchvision.ps1`) and Docker packaging (`Dockerfile.backend`, `frontend/Dockerfile`, `docker-compose.yml`), and updated `README.md` + project docs. No remote or Git push; no background server left running.

## Current outcome

- Independent Git `main` at `E:/PitchVision-AI` (no commits/remotes; old Football Analyst code never used).
- Unmodified external reference checkouts:
  - `E:/PitchVision-References/sports` at `e93359011b2b968a5ef0465613bf6a34f098c885` (MIT).
  - `E:/PitchVision-References/PnLCalib` at `42088864170f75ea02e76d20e9a9a1db59edb3e3` (code GPL-2.0-or-later; `SV_kp` + `SV_lines` weights CC BY 4.0 in `models/pnlcalib/` outside Git).
- Isolated Python 3.11.3 `.venv`, `uv.lock`, `uv pip check` PASS (83 packages, incl. `shapely==2.2.0`, `fastapi==0.165.0`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, `httpx==0.29.0`). PyTorch `2.6.0+cu124`, RTX 3050 6 GB Laptop GPU (CUDA verified). Set `YOLO_CONFIG_DIR=E:\PitchVision-AI\.ultralytics` for sandboxed runs.
- Combined Python test suite (project + upstream + FastAPI `TestClient` + real GPU inference incl. PnLCalib): **570 passed, 0 failed, 0 skipped in 153.53 s** (`benchmarks/tests.xml`).
- Frontend (`frontend/`): `npm run build` (`tsc --noEmit && vite build`) PASS (0 errors); Playwright `npm test` **4 passed, 0 failed** in `11.9 s`.
- Live FastAPI E2E against `outputs/app_workspace/pitchvision.db` (5 seeded `PnLCalib` jobs): `/api/health`, `/api/jobs` (5), `/report`, `/markdown?language=vi`, `/ask` (supported + `xG` Master §18 refusal), and CORS all verified `200 OK`.
- **Phase 11 `TASK-P11-01` FastAPI & Demo Workspace (`outputs/app_workspace/`):**
  - `backend/app/api.py`: `create_app(db_path, workspace_dir, cv_runner=None)` with CORS (`127.0.0.1:5173`, `localhost:5173`, `127.0.0.1:4173`), `/api/health`, `/api/jobs`, `/api/jobs/{id}`, `/api/jobs/upload` (sequential 1-job queue), `/report`, `/markdown`, `/ask`, and `/radar-video`.
  - `scripts/seed_demo_jobs.py`: idempotently seeded 5/5 `PnLCalib` clips (`750` frames each, `45–98` players, `0–7` events) into `outputs/app_workspace/pitchvision.db` + `match_report.json`.
- **Phase 04 `TASK-P04-02` 5-clip CUDA + GSR Ground-Truth evaluation (`outputs/unified_p04_pnlcalib/`, `benchmarks/gsr_ground_truth_eval_pnlcalib.json`, `docs/TASK_REPORT.md`):**
  - 5/5 clips completed `750/750` frames, `exit 0`, **0 schema violations**, peak torch VRAM **`1,866 MB`**, FPS **`0.69–1.54`** (`calib_stride=1`).
  - Pitch 105×68 MAE collapsed **8×–27×** to **`0.645–0.946 m`** across all 5 clips (Cleaned **`0.552–0.832 m`**, P90 **`1.22–1.77 m`**, `Out-of-Pitch` **`0.02%–0.63%`**), valid calibration coverage **`94.53%–100.00%`**, and Ball Pitch MAE improved >10× to **`0.72–1.19 m`** on demos.
- **Phase 02 `TASK-P02-07` 5-clip CUDA benchmark (`benchmarks/p02_upgraded_benchmark.json`, `docs/TASK_REPORT.md`):**
  - 5/5 clips (`SNGS-060`, `SNGS-097`, `SNGS-078`, `SNGS-187`, `SNGS-040`) completed `750/750` frames (`outputs/unified_p02_v2/`), `exit 0`, **0 schema violations**, peak torch VRAM **1,387 MB**, `scene_cuts_detected = 0`, protected SHA-256 hashes unchanged.
  - Calibration: `VALIDATION_FAILED` **894 → 1**; valid coverage (`OBSERVED + ESTIMATED`) **97.07%–100.00%** (68 frames recovered via LK optical flow); `step_jumps > 2m/f` improved **-19% to -38%** below Phase 01 baseline on all 5/5 clips.
  - Tracking: `CMCAwarePlayerTracker` stitched **19 track breaks** (`2–7` merges/clip), reducing canonical `unique_tracks` below raw ByteTrack on 5/5 clips.
  - Team & Speed: team flip rate **0.02%–0.05%** (down >98%), SigLIP skip **91.5%–95.9%**, demo throughput **2.09–3.58 FPS**.

## Models (verified on disk, outside Git)

- `models/football-player-detection.pt` (YOLOv8x detect, 4 classes, imgsz 1280) — SHA-256 verified.
- `models/football-ball-detection.pt` (YOLOv8x detect, 1 class, imgsz 640) — SHA-256 verified.
- `models/football-pitch-detection.pt` (YOLOv8x-pose, 32 keypoints) — SHA-256 verified.
- `models/siglip-base-patch16-224` (Apache-2.0, rev `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`) — verified.
- Scope in `configs/models.yaml`: `private_local_noncommercial_evaluation`, `redistribution_cleared: false`. No whole-project license assigned.

## Dataset status (Main Broadcast Camera)

- **Demo (5 clips, 5 distinct matches, `datasets/demo/`):** `SNGS-021` (game 2), `SNGS-060` (game 4), `SNGS-078` (game 5), `SNGS-097` (game 6), `SNGS-187` (game 11). All 1920×1080 @ 25 fps, 30.0 s (750/750 decoded frames), 0 hard cuts, visually reviewed via 12-frame contact sheets, paired with SoccerNet SN-GSR-2024 `Labels-GameState.json`.
- **Challenge (1 clip, `datasets/challenge/`):** `SNGS-040` (game 3, harsh stadium roof shadow), 750/750 frames, 0 cuts.
- **Benchmark only (retained, `datasets/test_videos/`):** 3 SoccerTrack v2 fixed panorama clips (CC BY 4.0, 4096×1080, 800 frames each).
- Manifest: `datasets/manifest.json` (`tests/test_broadcast_dataset.py` PASS). Attribution: `datasets/ATTRIBUTION.md`. Research-only, no footage redistribution, excluded from Git.

## Phase 01 baseline results (real inference)

- **6-mode unchanged upstream video baseline on `SNGS-060`** (`benchmarks/broadcast_baseline.json`, visual sheets in `outputs/baseline_reviews/`):
  - `PLAYER_DETECTION`: PASS, 4.72 FPS, 159.0 s, 1.84 GB RAM, 791 MB VRAM.
  - `BALL_DETECTION`: PASS, 1.22 FPS, 616.5 s, 1.68 GB RAM, 434 MB VRAM.
  - `PITCH_DETECTION`: PASS, 11.05 FPS, 67.9 s, 1.92 GB RAM, 438 MB VRAM.
  - `PLAYER_TRACKING`: PASS, 4.80 FPS, 156.3 s, 1.91 GB RAM, 791 MB VRAM.
  - `TEAM_CLASSIFICATION`: PASS, 2.12 FPS, 353.7 s, 1.91 GB RAM, 960 MB VRAM.
  - `RADAR`: PASS, 1.82 FPS, 413.1 s, 1.99 GB RAM, 1245 MB VRAM.
- **6-clip quantitative telemetry (4,500 frames)** (`benchmarks/baseline_telemetry.json`, full table in `docs/BASELINE_REPORT.md`):
  - Homography failures (`<4` keypoints → upstream `run_radar` crashes): 0/750 (`SNGS-060`), 3 (`SNGS-097`), 6 (`SNGS-021`), 16 (`SNGS-040`), 46 (`SNGS-187`), 51 (`SNGS-078`).
  - Physically impossible player jumps (`>2 m/frame`): **2.68%–12.16%** on demo, **19.62%** on challenge (`SNGS-040`). Median reprojection error **11.7–15.8 px**.
  - Track fragmentation: **54–107 unique tracks** per 30 s clip.
  - Ball coverage (stride 10): **49.3%–92.0%** on demo, **25.3%** on challenge (`SNGS-040`).
  - Team flips per frame on same track: **1.49%–6.41%** + cluster collapse visually seen on `SNGS-060` f150.

## Verified commands

```powershell
$env:YOLO_CONFIG_DIR='E:\PitchVision-AI\.ultralytics'
.\.venv\Scripts\uv pip check
$env:PITCHVISION_TEST_VIDEO='E:\PitchVision-AI\datasets\demo\SNGS-060\video.mp4'
.\.venv\Scripts\python -m pytest tests E:\PitchVision-References\sports\tests E:\PitchVision-References\sports\examples\_tests -q --import-mode=importlib -p no:cacheprovider --junitxml=benchmarks/tests.xml
```

## Remaining risks / non-Phase-01 constraints

- Official Roboflow weights lack per-file license notices (`redistribution_cleared: false`); SoccerNet GSR footage is research-only (no public redistribution).
- `SNGS-135` candidate stopped at 412/750 frames (optional 2nd challenge clip; not required for Phase 01 since 5 demo + 1 challenge are complete).

## Next work (Phase 02 remains in progress)

1. Chat A review of whole-pitch horizon policy and the measured projection/step-jump regressions; retain validation until an evidence-backed change is separately authorized.
2. Validate spatial calibration, real team identity and ball detection recall against appropriate ground truth. Do not substitute coasting availability or stable cluster IDs for detection/identity accuracy.
3. Review further tracking/CMC work separately; TASK-P02-05 keeps its original player tracking stage and does not claim CMC integration.

## TASK-P02-05 verified integration outcome

- Default `--engine upgraded` integrates calibration/confidence/flow, torso voting/query skipping, keeper centroids, and dense ROI/gated ball tracking. Explicit baseline retains the previous stage behavior. Optional schema fields preserve independent pitch and detection evidence.
- Five sequential RTX 3050 FP16 runs: 3,750/3,750 exported frames, all exit 0, zero schema violations; `outputs/unified_p02_upgraded/<clip>`. Reproducible comparisons and protected hashes: `benchmarks/p02_upgraded_benchmark.json`.

| Clip | FPS before → after | Seconds before → after | After VRAM MB | SigLIP skip % | Executed/skipped | Known team % |
|---|---|---|---|---|---|---|
| SNGS-060 | 1.811 → 3.524 | 414.11 → 212.84 | 1386.7 | 93.57 | 710/10330 | 98.28 |
| SNGS-097 | 1.734 → 2.354 | 432.45 → 318.54 | 1386.7 | 94.08 | 616/9789 | 98.36 |
| SNGS-078 | 2.020 → 2.264 | 371.27 → 331.21 | 1386.7 | 91.30 | 704/7391 | 97.50 |
| SNGS-187 | 1.603 → 2.343 | 467.86 → 320.08 | 1386.7 | 95.56 | 537/11549 | 98.88 |
| SNGS-040 | 1.915 → 1.846 | 391.64 → 406.31 | 1386.7 | 93.09 | 713/9603 | 98.02 |

| Clip | OK | FLOW | INSUFFICIENT | COLLINEAR | RANSAC_FAILED | VALIDATION_FAILED | EXHAUSTED |
|---|---|---|---|---|---|---|---|
| SNGS-060 | 734 | 0 | 0 | 0 | 0 | 16 | 0 |
| SNGS-097 | 515 | 3 | 0 | 0 | 0 | 232 | 0 |
| SNGS-078 | 524 | 10 | 41 | 0 | 0 | 175 | 0 |
| SNGS-187 | 316 | 4 | 42 | 0 | 0 | 388 | 0 |
| SNGS-040 | 651 | 5 | 11 | 0 | 0 | 83 | 0 |

- Calibration quality remains unresolved: step jumps rose on all five clips, missing calibration reaches 57.33% on SNGS-187. CPU failure replay found whole-pitch horizon rejection in nearly all validation failures. See `docs/TASK_REPORT.md` and per-clip diagnostics; no engine policy changed.
- Team queries skipped 91.30–95.56%; labels cover 97.50–98.88% of outfield records. Stability is not evidence of correct identity. Ball ESTIMATED frames remain detected=False and do not inflate coverage.
- Prior Phase 01 telemetry and upstream/adapter/baseline code remain unchanged. No commits/pushes. Next: Chat A review of calibration domain/stability, then separately authorized quality changes and ground-truth validation. Overall Phase 02 is not DONE.
