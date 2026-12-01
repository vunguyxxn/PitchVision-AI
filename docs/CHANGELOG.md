# Changelog

## 2026-12-01 — TASK-P15-15 DONE (Safe Project Cleanup & ~4.17 GB Storage Optimization)

- Deleted 31 verified Group C cache/temp entries (`6.60 MB`: `__pycache__`, `.pytest_cache`, Playwright report artifacts, and temporary profiling/benchmark `outputs/` folders).
- Quarantined 41 verified Group D & orphaned workspace items (`4,259.86 MB`) to `E:\PitchVision-Quarantine\p15_15\` with `restore_manifest.json` (15 orphan uploads, 9 orphan job dirs, `datasets/broadcast_candidates/*/img1` while preserving `Labels-GameState.json`, `datasets/broadcast_demo/`, and 6 old intermediate `outputs/` runs), reducing repo disk usage from **`14.80 GB` → `10.63 GB`**.
- Verified post-cleanup integrity & regression: `pitchvision.db` **59/59** paths valid (`0` broken), `pytest tests/test_api.py tests/test_ai_analyst.py tests/test_broadcast_dataset.py tests/test_pnlcalib_adapter.py` (**58 passed, 1 skipped, 0 failed** in `3.66 s`), `cd frontend && npm run build` (`212 ms`, `0` TS errors), and Playwright `npm test` (**3 passed, 0 failed** in `12.3 s`). Added `docs/CLEANUP_REPORT.md`.

## 2026-12-01 — TASK-P15-14 DONE (Obsidian & Champagne Gold Cinematic Landing Page)

- Upgraded `frontend/src/components/LandingPage.tsx` into 8 modular, strictly isolated sections under `frontend/src/components/landing/` (`LandingNav.tsx`, `HeroSection.tsx`, `InteractivePitch3D.tsx`, `ScrollStorySection.tsx`, `TechnologySection.tsx`, `StudioPreviewSection.tsx`, `TacticalTabsSection.tsx`, `HowItWorksSection.tsx`) with scoped `.lp-*` styles in `frontend/src/styles.css` (zero changes to `backend/` or any Workspace component, preserving exact `LandingPage` props).
- Implemented pure React + CSS 3D Perspective + SVG + `IntersectionObserver` + `requestAnimationFrame` (pauses off-screen/hidden, supports `prefers-reduced-motion`) with explicit `Minh họa công nghệ · Technology Preview` badges and verified PitchVision AI metrics (`0.68 m MAE`, `90.6% Team Acc`, `0.67 m Ball MAE`).
- Verified `cd frontend && npm run build` (`331 ms`, `0` TS errors) and Playwright `npm test` (**3 passed, 0 failed** in `16.2 s`, 0 page errors).

## 2026-12-01 — TASK-P15-13 DONE (Plain-Vietnamese AI Analyst Reports & Clean Formatted Report UI)

- Rewrote `backend/ai/analyst.py` (`language="vi"`) with `_render_vi()` replacing raw `json.dumps(claim.metrics)` with natural, 1-decimal plain-Vietnamese sentences across all 6 evidence categories, concise plain-Vietnamese `_scope("vi")` & refusal text, friendly Vietnamese headings in `generate_tactical_report_markdown()`, and expanded everyday Vietnamese Q&A routing (no `Voronoi`, `Pitch Control`, `ESTIMATED`, `EMA`, `calibration`, `Master §18`, or `Raw JSON` in Vietnamese output).
- Updated `frontend/src/components/AnalystPanel.tsx` and `frontend/src/App.tsx` with jargon-free Vietnamese labels, `FormattedTextBlock` (`h3`/`h4`/`ul`/`li`/`strong`) rendering instead of raw `<pre>`, and collapsed `<details>` (`Xem số liệu gốc`).
- Updated `tests/test_ai_analyst.py` and `frontend/e2e/dashboard.spec.ts`; verified `pytest tests/test_ai_analyst.py tests/test_api.py` (**54 passed, 0 failed** in `2.30 s`), `cd frontend && npm run build` (`188 ms`, `0` errors), and Playwright `npm test` (**3 passed, 0 failed** in `9.8 s`).

## 2026-12-01 — TASK-P15-12 DONE (FastTeamClassifier PCA+KMeans, 14-Keyframe Pass 1 & Batched Ball Fullscan)

- Added `FastTeamClassifier` in `backend/cv/team/fast_classifier.py` (exported in `backend/cv/team/__init__.py`) using FP16 `SigLIP` (`batch_size=32`), L2-normalized `PCA(n_components=min(8, n_samples - 1), random_state=42)`, and deterministic `KMeans(n_clusters=2, n_init=10, random_state=42)` for `upgraded` mode (leaving `E:/PitchVision-References/sports` and `--engine baseline` untouched).
- Optimized `UnifiedCVPipeline.run()` Pass 1 (`backend/cv/pipeline/unified.py`) to sample 14 evenly spaced keyframes in a single `cap.grab()` pass (`_sample_keyframes`) with batched FP16 Player YOLO (`detect_players_batch`), and replaced sequential `sv.InferenceSlicer` fullscan in `build_upgraded_stages` with `detect_fullscan_batched()`.
- Cached `FastTeamClassifier` in `backend/app/api.py` (`warm_cache["team_clf"]`), and verified `TemporalHomographyFilter.prepare_frame()` (`temporal.py`) and `SparseOpticalFlowCMC._to_downscaled_gray()` (`cmc.py`) already downscale 1080p frames to `<= 640×360` before LK optical flow.
- Real RTX 3050 6 GB benchmark (`SNGS-060`, 30 s, `frame_stride=2`): **`91.98 s`** warm wall-clock (down from `121.6 s`, Pass 1 = **`4.18 s`**), `375` frames, **`0.684 m`** Pitch MAE (Cleaned `0.713 m`), **`90.64%`** Team Accuracy, **`0.666 m`** Ball Pitch MAE, **`1,461.2 MB`** peak VRAM.
- Verified `pytest tests/test_api.py tests/test_pnlcalib_adapter.py tests/test_calibration.py tests/test_tracking_cmc.py tests/test_team_voting.py -q -p no:cacheprovider` (**116 passed, 1 skipped, 0 failed** in `9.68 s`).

## 2026-12-01 — TASK-P15-11 DONE (GPU-Batched 12.5 FPS Detailed Pipeline & 60 FPS Smooth Interpolation)

- Removed the 2-mode `fast`/`accurate` toggle & `frame_stride=12` preset from `frontend/src/{api/client.ts,components/UploadPanel.tsx}` and `backend/app/api.py`, restoring a single unified **`Phân tích Video`** upload flow.
- Added `player_batch_size` (`detect_players_batch`, default `1` CLI / `8` API upload) in `backend/cv/pipeline/unified.py` and configured API upload with `frame_stride=2` (`12.5 FPS`, `375` frames), `player_batch_size=8`, `player_imgsz=768`, `calib_stride=12` (`max_recovery_frames=12`), `ball_fullscan_stride=6`, `team_lock_votes=4`, `half=True`.
- Added `sampleInterpolatedOverlayFrame()` in `frontend/src/utils/overlayLookup.ts` wired into `StudioVideoPlayer.tsx` (`<canvas>`) and `FifaPitchSvg.tsx` (`Radar 2D`) for smooth 60 FPS interpolation strictly between adjacent tracked frames (`<= 0.15 s`) for matching `track_id`s.
- Real RTX 3050 6 GB benchmark (`SNGS-060`, 30 s): `375` frames, **`0.684 m`** Pitch MAE (Cleaned `0.713 m`), **`90.4%`** Team Accuracy, **`0.671 m`** Ball Pitch MAE, **`2,029.0 MB`** peak VRAM, **`121.6 s`** warm wall-clock.
- Verified `pytest tests/test_api.py tests/test_pnlcalib_adapter.py` (**11 passed, 0 failed** in `12.21 s`), `cd frontend && npm run build` (`219 ms`, `0` errors), and Playwright `npm test` (**3 passed, 0 failed** in `9.3 s`).

## 2026-12-01 — TASK-P15-10 DONE (Fast ~44s Real GPU Demo Mode & Warm Model Cache)

- Added `--frame-stride` (using `cap.grab()` while preserving true `frame_id` & `timestamp_s`), `--player-imgsz`, `team_lock_votes`, `cancel_event`, and `progress_cb` to `backend/cv/pipeline/unified.py`.
- Upgraded `backend/app/api.py` (`POST /api/jobs/upload` `mode="fast"|"accurate"`) to run CV in-process with a cached GPU `ModelBundle` + `PnLCalibEngine` (eliminating `15.70 s` cold-start on repeat uploads) and lazy on-demand `radar-video` export; added 2-mode selector (`⚡ Nhanh · Demo (~35–45s)` / `🎯 Chi tiết · Full 25 FPS`) in `frontend/src/components/UploadPanel.tsx` & `client.ts`.
- Verified real RTX 3050 6 GB Fast Mode on `SNGS-060` (30 s, 750 frames): **`44.01 s`** warm wall-clock, **`0.887 m`** SoccerNet GSR Pitch MAE, **`86.67%`** Team Accuracy, **`0.888 m`** Ball Pitch MAE, **`2,029.4 MB`** peak VRAM.
- Verified `pytest tests/test_api.py tests/test_pnlcalib_adapter.py` (**11 passed, 0 failed** in `12.02 s`), `cd frontend && npm run build` (`249 ms`, `0` errors), and Playwright `npm test` (**3 passed, 0 failed** in `10.4 s`).

## 2026-12-01 — TASK-P15-09 DONE (Zero Layout Shift During Tactics Board Playback)

- Replaced the conditional fallback status `<p>` in `frontend/src/components/TacticsBoard.tsx` with an always-mounted fixed-height (`minHeight: 20, lineHeight: '20px', whiteSpace: 'nowrap'`) status line covering all 4 states, and locked the header mode pill/toolbar to single-line `nowrap` to eliminate vertical layout shift during playback.
- Verified `cd frontend && npm run build` (`376 ms`, `0` errors) and Playwright `npm test` (**3 passed, 0 failed** in `14.4 s`).

## 2026-12-01 — TASK-P15-08 DONE (Tactics Board Pause Sync, Calibration Fallback & Smooth Drag Fix)

- Fixed `frontend/src/components/TacticsBoard.tsx`: guarded `currentTime` sync with `prevCurrentTimeRef` so Pause never resets `boardTime` (syncs `onSeekTime(boardTime)` on Pause), added `±38`-frame (`~1.5 s`) nearest-valid-frame fallback with honest timestamp notice on calibration drops, and hardened token/ball dragging & drawing (`touchAction: 'none'`, `userSelect: 'none'`, `manualTokensRef` synchronous snapshot, safe `setPointerCapture`, `onPointerCancel`).
- Added Play → Pause time-retention assertion in `frontend/e2e/dashboard.spec.ts`; verified `cd frontend && npm run build` (`281 ms`, `0` errors) and Playwright `npm test` (**3 passed, 0 failed** in `11.6 s`).

## 2026-12-01 — TASK-P15-07 DONE (Interactive Coach Tactics Board Synced to Real Video Coordinates)

- Created `frontend/src/components/TacticsBoard.tsx` (100% independent React + SVG, zero new dependencies) and integrated it into `Phân tích Chiến thuật` (`frontend/src/App.tsx`, keeping `TeamComparisonPanel` below).
- Automatically seeds player tokens & ball from real `PnLCalib` `overlayFrames` at `currentTime` (or `avg_position_m` in local JSON mode), supports drag-and-drop simulation, 9 coach drawing/annotation tools (`Di chuyển`, `Chuyền`, `Chạy chỗ`, `Rê bóng`, `Sút`, `Đường nối`, `Vẽ tay`, `Vùng`, `+ Cầu thủ`), `Hoàn tác`, `Xóa nét vẽ`, `Xuất ảnh PNG ↓`, `Cả sân / Nửa trái / Nửa phải` views, real underlay toggles, video time scrubber, and `↺ Khôi phục tọa độ Video` with strict Master §18 honesty badges.
- Verified `cd frontend && npm run build` (`321 ms`, `0` errors) and Playwright `npm test` (**3 passed, 0 failed** in `14.1 s`).

## 2026-12-01 — TASK-P15-06 DONE (Immediate Upload Analysis, Stale Cleanup & Match Delete)

- Added `JobStore.delete_job()` & `cleanup_incomplete_jobs()` (`backend/app/storage.py`), startup stale-job cleanup in `create_app()`, `DELETE /api/jobs/{job_id}`, and immediate upload replacement (cancels/terminates any active upload subprocess instead of queuing) in `backend/app/api.py`. Cleaned 7 stale rows from `outputs/app_workspace/pitchvision.db`.
- Updated `frontend/src/{api/client.ts,components/UploadPanel.tsx,App.tsx}` so `Thư viện Trận đấu` shows only `COMPLETED` matches with a `Xóa` button (`DELETE /api/jobs/{id}`) and removes queue wording.
- Verified `pytest tests/test_api.py` (**7 passed, 0 failed** in `2.60 s`), `cd frontend && npm run build` (`247 ms`, `0` errors), and Playwright `npm test` (**3 passed, 0 failed** in `9.7 s`).

## 2026-12-01 — TASK-P15-05 DONE (Broadcast Feet-Coordinate Canvas Overlay + Live 2D Radar Tab)

- Added `GET /api/jobs/{job_id}/overlay-frames` in `backend/app/api.py` streaming `frames.jsonl` into compact `{width, height, fps, frames}` tuples (`team_code`, pixel feet coordinates, and nullable pitch meters); verified alongside H.264 `ensure_h264_mp4` in `tests/test_api.py` & `tests/test_visualization_report.py` (**27 passed, 0 failed** in `4.01 s`).
- Upgraded `StudioVideoPlayer.tsx` to play native H.264 `/source-video` with a synchronized `<canvas>` under-feet ellipse + `#ID · X.X, Y.Ym` coordinate overlay (`requestAnimationFrame` + binary search, instant `Bật/Tắt tọa độ` toggle without video reload, preserved in Fullscreen).
- Added live **`Radar 2D`** tab (default in `Match Studio`) to `FifaPitchSvg.tsx` synced to `video.currentTime` with clickable player dots and ball trail, alongside `Nhiệt Đội 0/1`, `Nhiệt Cầu thủ`, `Đường tuyến đội`, and `Mũi tên sự kiện`. Verified `npm run build` (`304 ms`, `0` errors) and Playwright `npm test` (**3 passed, 0 failed** in `13.8 s`).

## 2026-12-01 — TASK-P15-04 DONE (Browser-Compatible H.264 `radar_overlay.mp4` Transcode)

- Added `read_video_fourcc()` and `ensure_h264_mp4()` in `backend/visualization/radar.py` using bundled `imageio_ffmpeg.get_ffmpeg_exe()` (`libx264`, `yuv420p`, `+faststart`), wired into `PitchVisionService.export_radar_video()` (`backend/app/service.py`) and `GET /api/jobs/{job_id}/radar-video` (`backend/app/api.py`).
- Transcoded all existing `outputs/app_workspace/**/radar_overlay.mp4` files (`SNGS-040`, `SNGS-060`: `fmp4 -> h264`, `750` frames each).
- Added H.264 FourCC & idempotency unit tests in `tests/test_api.py` and `tests/test_visualization_report.py`; `pytest` passed **27 passed, 0 failed** in `4.72 s`.

## 2026-12-01 — TASK-P15-03 DONE (Luxury Editorial UI Redesign & 7-View Match Studio Workspace)

- Added `GET /api/jobs/{job_id}/source-video` and `GET /api/jobs/{job_id}/timeline` (60-bucket streaming `frames.jsonl` aggregation) in `backend/app/api.py`, with unit tests in `tests/test_api.py` (**6 passed, 0 failed** in `2.00 s`).
- Ported the obsidian/gold/ivory/blue luxury design system (`frontend/src/styles.css`, `BrandLogo.tsx`, `Toast.tsx`) with zero external CDN dependencies and implemented the two-mode **Landing Page ↔ 7-View Sidebar Workspace** (`Overview`, `Match Library`, `Match Studio`, `Tactical Analysis`, `Player Intelligence`, `Match Reports`, `Diagnostics`).
- Built `StudioVideoPlayer.tsx` (`Play/Pause`, `Seek`, `0.5×/1×/2×`, real `Overlay on/off` switching `radar-video` ↔ `source-video`, `Expand`), `EvidenceTimeline.tsx` synced to `/timeline` + video playhead, gold/blue `FifaPitchSvg.tsx`, clickable event-to-video seek, Raw JSON Inspector + `Export JSON ↓`, and live `GET /api/health` diagnostics — strictly backed by real PitchVision AI data.
- Verified `frontend` `npm run build` (`331 ms`, `0` errors) and Playwright `npm test` (**3 passed, 0 failed** in `9.3 s`).

## 2026-12-01 — TASK-P15-02 DONE (Upload-First UX, Live Stage Progress, Team Heatmaps & Quick Analyst Chips)

- Upgraded `backend/app/api.py` default upload runner to `--engine upgraded --calibrator pnlcalib --calib-stride 2 --half` with multi-stage SQLite progress updates (`CV 10%→80%`, `REPORT 85%`, `RADAR_VIDEO 92%`, `COMPLETED 100%`) and automatic `radar_overlay.mp4` export before completion.
- Upgraded `frontend/src/{App,components/UploadPanel,components/FifaPitchSvg,components/AnalystPanel}.tsx` for an Upload-First UX: auto-connects on mount with 1-click match chips (`SNGS-060`, etc.), drag-and-drop `.mp4` dropzone + 4-step live progress bar, always-visible `<video controls>` Radar 2D player, **Team 0 / Team 1 Heatmaps** aggregated by `valid_samples`, auto-loaded Vietnamese Markdown report, and 4 quick-question chips (incl. Master §18 `xG` check).
- Verified `frontend` `npm run build` (`177 ms`, `0` errors), Playwright `npm test` (**5 passed, 0 failed** in `10.3 s`), and `pytest tests/test_api.py` (**6 passed, 0 failed** in `2.36 s`).

## 2026-12-01 — TASK-P15-01 DONE (Phase 12 Upload UI + Phase 15 E2E, Launcher, Docker & Final Docs)

- Completed Phase 12 frontend upload & live polling: added `uploadVideoJob` in `frontend/src/api/client.ts`, created `frontend/src/components/UploadPanel.tsx` (2 s polling, progress bar, auto-load on `COMPLETED`, error handling), wired into `frontend/src/App.tsx`, and added `--bypass-lock` in `frontend/playwright.config.ts`. Verified `npm run build` (`0` errors) and Playwright `npm test` (**4 passed, 0 failed** in `11.9 s`).
- Verified live FastAPI E2E against the 5 seeded `PnLCalib` jobs in `outputs/app_workspace/pitchvision.db` (`/api/health`, `/api/jobs`, `/report`, `/markdown?language=vi`, `/ask` + Master §18 `xG` refusal, CORS) and stopped the temporary server cleanly.
- Added one-command launcher `scripts/start_pitchvision.ps1` and Docker packaging (`Dockerfile.backend`, `frontend/Dockerfile`, `docker-compose.yml`) mounting `./models`, `./datasets`, `./outputs` via volumes without baking weights or videos.
- Re-ran full combined `pytest`: **570 passed, 0 failed, 0 skipped** in `153.53 s` (`benchmarks/tests.xml`). Updated `README.md`, `TASK_REPORT.md`, `PROJECT_STATE.md`, `ROADMAP.md`, and `CHANGELOG.md`.

## 2026-12-01 — TASK-P11-01 DONE (FastAPI Backend Server & 5-Match Demo Seeder)

- Installed and pinned `fastapi==0.165.0`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, and `httpx==0.29.0` in `pyproject.toml`; `uv pip check` passed (83 packages compatible).
- Implemented thin FastAPI server `backend/app/api.py` (`create_app`) delegating to `JobStore` and `PitchVisionService`, with CORS (`127.0.0.1:5173`, `localhost:5173`, `127.0.0.1:4173`), sequential single-worker upload queue (`POST /api/jobs/upload`), `GET /api/health`, `/api/jobs`, `/api/jobs/{id}`, `/report`, `/markdown`, `POST /ask`, and `/radar-video` (`FileResponse` with lazy `radar_overlay.mp4` export).
- Added `scripts/seed_demo_jobs.py` (idempotently seeded all 5 completed `PnLCalib` runs `SNGS-060`, `SNGS-097`, `SNGS-078`, `SNGS-187`, `SNGS-040` into `outputs/app_workspace/pitchvision.db` + `match_report.json`) and `scripts/run_api.py`.
- Added 100% CPU `TestClient` suite `tests/test_api.py`; full combined `pytest`: **570 passed, 0 failed, 0 skipped** in 92.96 s (`benchmarks/tests.xml`). Updated `TASK_REPORT.md`, `PROJECT_STATE.md`, `ARCHITECTURE.md`, and `CHANGELOG.md`.

## 2026-12-01 — TASK-P04-02 DONE (`mguti97/PnLCalib` Pluggable Integration — Sub-1 m Localization)

- Cloned `mguti97/PnLCalib` unmodified to `E:/PitchVision-References/PnLCalib` (commit `42088864170f75ea02e76d20e9a9a1db59edb3e3`, GPL-2.0-or-later), downloaded & SHA-256 hashed official `SV_kp` + `SV_lines` weights (CC BY 4.0) into `models/pnlcalib/`, installed & pinned `shapely==2.2.0` (`uv pip check` 68 packages compatible), and updated `configs/models.yaml` and `docs/THIRD_PARTY_LICENSES.md`.
- Implemented thin adapter `backend/cv/calibration/pnlcalib_adapter.py` (`PnLCalibEngine`, 3D `K,R,t -> H_img_to_fifa_cm` conversion + teleport guard + LK optical-flow fallback) and wired `--calibrator {yolo,pnlcalib}` + `--calib-stride` into `backend/cv/pipeline/{models,unified}.py` (preserving `--calibrator yolo` and `--engine baseline`).
- Added `tests/test_pnlcalib_adapter.py`; full combined `pytest`: **564 passed, 0 failed, 0 skipped** in 147.66 s (`benchmarks/tests.xml`).
- Completed 5-clip sequential CUDA benchmark (`outputs/unified_p04_pnlcalib/`) & SoccerNet GSR evaluation (`benchmarks/gsr_ground_truth_eval_pnlcalib.json`): 0 schema violations, peak VRAM `1,866 MB`, valid calibration **94.53%–100.00%**, Pitch 105×68 MAE collapsed **8×–27×** to **0.645–0.946 m** (cleaned **0.552–0.832 m**, P90 **1.22–1.77 m**, `Out-of-Pitch` **0.02%–0.63%**), and Ball Pitch MAE improved >10× to **0.72–1.19 m** on demos. Updated `TASK_REPORT.md`, `BASELINE_REPORT.md`, `PROJECT_STATE.md`, and `DECISIONS.md` (ADR-002).

## 2026-12-01 — TASK-P04-01 Completed (FIFA 105×68 Template, Teleport Guard & Ball Static-FP/Bounds Filter)

- Upgraded `--engine upgraded` to exact FIFA `105×68 m` pitch template (`FIFA_PITCH_PARAMS`), recorded `pitch_length_m`/`pitch_width_m` in `run_summary.json`, and updated `gsr_eval.py` to auto-detect pitch dimensions (`--engine baseline` 120×70 untouched).
- Added camera-center teleport guard (`max_camera_center_jump_m=15.0`, `TEMPORAL_TELEPORT_REJECTED` + bounded LK optical-flow fallback) in `backend/cv/calibration/engine.py` and `schema.py`.
- Added static-FP unlock (`max_static_frames=35`, `static_radius_px=4.0`) in `backend/cv/ball/tracker.py` and pitch-bounds ball candidate filtering (`±3.0 m`) in `backend/cv/pipeline/unified.py`.
- Added unit tests in `test_calibration.py`, `test_ball_tracker.py`, `test_gsr_eval.py`; full combined `pytest`: **428 passed, 0 failed, 0 skipped** in 80.62 s (`benchmarks/tests.xml`).
- Re-ran sequential 5-clip CUDA benchmark (`outputs/unified_p04_v1/`) and SoccerNet GSR evaluation (`benchmarks/gsr_ground_truth_eval_p04.json`, preserving `gsr_ground_truth_eval.json` as Phase 02 Before reference): 0 schema violations, faster FPS on 5/5 clips (`1.76–3.70 FPS`), major MAE drop on `SNGS-097` (`9.16 → 7.37 m`, -19.5%), `SNGS-040` (`12.81 → 12.06 m`), and `SNGS-187` (`20.11 → 19.03 m`), and improved Ball F1 on `SNGS-078` (`0.634 → 0.656`) and `SNGS-097` (`0.320 → 0.328`). Documented remaining multi-frame symmetry flips and in-pitch panning ball FP honestly in `docs/TASK_REPORT.md`.

## 2026-12-01 — TASK-P03-01 DONE (SoccerNet SN-GSR-2024 Ground-Truth Evaluator & 5-Clip Benchmark)

- Added 100% CPU ground-truth evaluator (`backend/cv/evaluation/{__init__,gsr_eval}.py`), CLI (`scripts/evaluate_gsr_ground_truth.py`), and 4 unit tests (`tests/test_gsr_eval.py`). Full combined `pytest`: **426 passed, 0 failed, 0 skipped** in 91.49 s (`benchmarks/tests.xml`).
- Evaluated all 5 `outputs/unified_p02_v2/*` clips (3,750 labeled frames) against official SoccerNet `Labels-GameState.json` in 5.47 s (`benchmarks/gsr_ground_truth_eval.json`): People Det F1 `0.821–0.917`, Tracking IDF1 `0.514–0.711`, Team Accuracy `82.1%–97.0%`, Ball F1 `0.276–0.634` on demos (`0.002` false-positive lock on `SNGS-040`), Pitch MAE (`105×68 m`) `4.84–20.11 m` (cleaned `4.83–19.02 m`), exposing left/right symmetric landmark flips on `SNGS-078`/`SNGS-187`.
- Updated `docs/TASK_REPORT.md`, `docs/BASELINE_REPORT.md`, and `docs/PROJECT_STATE.md`. No GPU re-runs, no pipeline/calibration/upstream changes, no commit/push.

## 2026-12-01 — TASK-P02-07 DONE (Calibration Regression Fix + CMC Tracking & Scene-Cut Integration)

- Fixed `backend/cv/calibration/{validator,homography,temporal,engine}.py`: switched horizon/orientation validation to the observed visible inlier domain (`VALIDATION_FAILED` across 5 clips dropped from 894 → 1 frame), calibrated RANSAC gate (`60 px` / `max_reproj_err_px=35 px`) + direct pitch-space all-inlier refit, and switched temporal smoothing to observed visible pitch landmarks (`smoothing_alpha=0.30`).
- Integrated `CMCAwarePlayerTracker` and `SceneCutDetector` (`backend/cv/tracking/`) into `build_upgraded_stages` (`backend/cv/pipeline/unified.py`), with synchronized `reset()` on hard scene cuts and persisted CMC/cut counters in `run_summary.json` (`--engine baseline` untouched).
- Updated `tests/test_calibration.py`, `tests/test_unified_pipeline.py`, and `scripts/run_p02_upgraded_benchmark.py`. Full combined `pytest`: **422 passed, 0 failed, 0 skipped** in 76.10 s (`benchmarks/tests.xml`).
- Re-ran sequential 5-clip CUDA benchmark (`outputs/unified_p02_v2/`, `benchmarks/p02_upgraded_benchmark.json`): valid calibration **97.07%–100.00%** on all 5 clips (68 frames recovered via LK flow), `step_jumps > 2m/f` improved **-19% to -38%** below Phase 01 baseline on all 5/5 clips, **19 CMC track stitches**, team flips **0.02%–0.05%**, SigLIP skip **91.5%–95.9%**, 0 schema violations, protected hashes verified.

## 2026-12-01 — TASK-P02-05 integration and real Before/After benchmark

- Added default upgraded engine with confidence-aware calibration/LK, torso fit and track voting, keeper resolution, dense ROI ball detection and gated coasting. Explicit baseline builder retained; schema preserves recovery, optional calibration metrics and independent ball tracking evidence.
- Added streaming telemetry, 13 mocked CPU/schema/CLI integration tests, sequential benchmark/audit and CPU validation replay utilities. Final combined project/upstream/example/inference suite: **364 passed, 0 failed, 0 skipped**, 41 warnings in 76.76s (`benchmarks/tests.xml`), including seven existing workspace CMC tests outside this task scope.
- Five sequential CUDA FP16 clips completed 750/750 frames each, exit 0 and no schema violations. FPS: SNGS-060 3.524; SNGS-097 2.354; SNGS-078 2.264; SNGS-187 2.343; SNGS-040 1.846. Peak torch VRAM about 1386.7 MB; SigLIP skip 91.30–95.56%.
- Recorded regressions rather than tuning validation away: calibration missing up to 57.33%, >2m steps increased on all clips, SNGS-040 runtime worse. Diagnostics localize most rejections to whole-pitch horizon checks; no calibration quality acceptance claimed. Dense ball observed/estimated/missing are separate and differ in denominator from stride-10 baseline.
- Wrote `benchmarks/p02_upgraded_benchmark.json` and per-clip outputs/diagnostics; updated task, project state and baseline reports. Protected hashes unchanged; upstream/standalone engines untouched. No commit/push.


## 2026-12-01 — Phase 02 TASK-P02-01 DONE (Unified Single-Pass Structured CV Pipeline)

- Added `backend/cv/pipeline/schema.py`, `models.py`, `exporter.py`, and `unified.py` (`python -m backend.cv.pipeline.unified`) with pluggable `PipelineStages`, streaming `frames.jsonl` + `run_summary.json`, `--half` FP16 support on CUDA, and safe `<4`-keypoint / solver / non-finite calibration guard (`OBSERVED` / `ESTIMATED` / `INVALID` / `MISSING`).
- Added `tests/test_unified_pipeline.py` (4 mocked CPU unit tests + 1 `@pytest.mark.inference` 30-frame CUDA test). Combined `pytest`: **194 passed, 0 failed, 0 skipped** in 90.80 s (`benchmarks/tests.xml`).
- Ran 3 sequential 750-frame real GPU inference benchmarks on RTX 3050 (`--ball-stride 10`): `SNGS-060` FP32 (1.539 FPS, 1730 MB VRAM), `SNGS-060` FP16 (1.521 FPS, 1387 MB VRAM, -19.9% VRAM), and `SNGS-097` FP16 (1.879 FPS, 1387 MB VRAM, 0 crash on 3 `<4`-keypoint frames `[329, 330, 331]`, 0 schema violations).
- Wrote `docs/TASK_REPORT.md` and updated `docs/PROJECT_STATE.md` and `docs/ARCHITECTURE.md`. Upstream `E:/PitchVision-References/sports`, `roboflow_adapter.py`, `baseline.py`, and Phase 01 benchmark JSONs remain untouched.

## 2026-12-01 — Phase 01 DONE (Antigravity takeover & real broadcast baseline)

- Completed handover audit (`docs/ANTIGRAVITY_HANDOVER.md`); fixed sandbox-incompatible `git -C` upstream check (`verify_upstream` via `--git-dir` + `hash-object`), stale blocker smoke test, and missing `peak_ram_bytes`/`peak_vram_bytes` reporting in `backend/cv/pipeline/baseline.py`.
- Built and verified 6 Main Broadcast Camera clips (1920×1080 @ 25 fps, 30.0 s, 750/750 decoded frames, 0 hard cuts, visually inspected via 12-frame contact sheets) from SoccerNet SN-GSR-2024: 5 demo clips from 5 distinct matches (`SNGS-021`, `SNGS-060`, `SNGS-078`, `SNGS-097`, `SNGS-187`) + 1 challenge clip (`SNGS-040`). Added `datasets/manifest.json`, `tests/test_broadcast_dataset.py`, and SoccerNet GSR attribution.
- Executed unchanged upstream Roboflow Sports across all 6 modes on `SNGS-060` (CUDA RTX 3050 6 GB): all 6 PASS (1.22–11.05 FPS, peak torch VRAM 434–1245 MB) with visual review sheets in `outputs/baseline_reviews/`.
- Measured quantitative baseline telemetry across all 6 clips / 4,500 frames (`scripts/measure_baseline_telemetry.py` → `benchmarks/baseline_telemetry.json`), identifying homography instability/crash (`<4` keypoints on 5/6 clips, 2.7–19.6% `>2 m/frame` jumps) as Bottleneck #1, followed by tracking fragmentation, ball coverage under shadow, and per-frame team flips.
- Full test suite (project + upstream + real-frame GPU inference): **189 passed, 0 failed, 0 skipped** in 55.32 s. Updated `BASELINE_REPORT.md`, `PROJECT_STATE.md`, `ROADMAP.md`, `THIRD_PARTY_LICENSES.md`, and `DECISIONS.md`.

## 2026-11-30 — Phase 01 authorized SoccerTrack follow-up

- Verified stored HF authentication and access to a gated dataset file without exposing tokens or account identity.
- Pinned SoccerTrack v2 release v1.2, revision 325bd4c57ee8e135ab652f3921d274526ada496b. Downloaded only three MOT clips (117093, 118575, 118576) and corresponding annotations; no full halves/dataset.
- Added preparation utilities/CLI and five tests using real data. Produced three native 4096×1080, 25 fps, 32-second clips with 800 decoded frames and 17,600 GT rows each; preserved identities/boxes, rebased frame IDs and generated explicit source-frame/timestamp maps and SHA-256 provenance.
- Initial passthrough-timestamp outputs failed full-decode count validation (799 vs 800). Preserved failure evidence; fixed with explicit frame-derived 25 fps CFR timestamps and verified every output.
- Ran real upstream TeamClassifier with local SigLIP and GT crops on CUDA for all three matches: 176 fit crops + 66 predictions each. Saved diagnostics and actual timings/allocated VRAM. Single-frame visual review showed mixed jersey teams in one cluster; no team accuracy or detector success claimed.
- Attempted all six CLI modes for each prepared video: 18 BLOCKED/exit 2 at original checkpoint clearance. Updated baseline JSON without presenting preflight as inference.
- Combined project/upstream tests: 186 passed, 1 skipped, 12 warnings in 77.52s. Detector-inference skip retained; original YOLO/pitch/ball baseline remains incomplete.
- Updated manifest, attribution, license assessment, README and handoff reports. Kept Phase 01 active; no Phase 02, remote publication or secret/data tracking.

## 2026-11-30 — Phase 01, incomplete

- Initialized independent PitchVision AI Git repository on main and requested modular directory layout.
- Inspected actual Windows/CPU/RAM/GPU/disk/Python/Git/FFmpeg environment; verified CUDA tensor execution with project-local PyTorch 2.6.0+cu124.
- Cloned Roboflow Sports outside project and pinned e93359011b2b968a5ef0465613bf6a34f098c885. Audited soccer source, common helpers, pitch config, notebooks, setup, licenses and tests.
- Installed isolated Python 3.11 environment with pinned direct dependencies and uv.lock. Dependency conflict check passed. Retained available upstream/distribution notices and inventories.
- Added reviewed model registry and safe license gating; downloaded official Google SigLIP at pinned revision, recorded hashes, verified local vision-model/processor loading. Detection weights remain blocked by unresolved exact artifact rights.
- Added draft upstream adapter, model lifecycle boundary, headless CLI, validation, logging and explicit persisted status. Recorded six actual BLOCKED preflights; no original inference or video outputs claimed.
- Investigated SoccerTrack v2 per user clarification: verified CC BY 4.0 data license, recorded attribution, enumerated official mirror without bulk downloading, confirmed three chosen video files return quota HTML. HF canonical source remains gated. No access restrictions bypassed.
- Evaluated official Apache-licensed RF-DETR alternatives; generic COCO models are not a drop-in replacement for football roles and pitch landmarks. No substitute pipeline installed.
- Ran project/upstream tests: initial collection failed under default import mode; rerun with upstream's importlib mode passed 181, skipped 1, warned 12. Fixed WindowsPath/psutil inspection error and retained issue history.
- Final project rerun passed 19 with 1 real-inference skip; exact upstream example import passed. Downloader rerun verified exit 2 for unresolved assets and retained pinned SigLIP hashes; no inference status was promoted.
- Created all requested management reports and honest null baseline metrics; marked Phase 01 incomplete, no Phase 02 work started.
- No commit, remote repository, push, system driver change, old-project reuse, paid signup or secret/video/weight tracking.
