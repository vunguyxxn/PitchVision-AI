# Phase 01 baseline report — DONE (verified)

Updated 2026-12-01 (Asia/Bangkok). Real inference baseline completed on **Main Broadcast Camera** footage using the unchanged, pinned Roboflow Sports (`e93359011b2b968a5ef0465613bf6a34f098c885`) and official checkpoints under scoped `private_local_noncommercial_evaluation` terms (`configs/models.yaml`). No mock data or synthetic metrics.

## 1. Verified Main Broadcast Camera dataset (SoccerNet SN-GSR-2024)

Six 30.0 s clips (1920×1080 @ 25 fps, 750/750 decoded frames, 0 hard cuts, visually reviewed via 12-frame contact sheets) from six distinct matches (`datasets/manifest.json`):

- **Demo (5 distinct matches):** `SNGS-021` (game 2, Kick-off), `SNGS-060` (game 4, Kick-off), `SNGS-078` (game 5, Clearance/transition), `SNGS-097` (game 6, Shots on target, evening), `SNGS-187` (game 11, Corner/counterattack).
- **Challenge (1 match):** `SNGS-040` (game 3, Corner, harsh stadium roof shadow).
- **Benchmark only (retained, not demo):** 3 SoccerTrack v2 fixed panorama clips (`datasets/test_videos/manifest.json`, CC BY 4.0).

## 2. Unchanged upstream 6-mode video baseline (`SNGS-060`)

Executed via `scripts/run_baseline_matrix.py` (one fresh subprocess per mode, CUDA RTX 3050 6 GB Laptop, PyTorch 2.6.0+cu124, Ultralytics 8.3.70, Supervision 0.25.1). Full records in `benchmarks/broadcast_baseline.json`; visual review sheets in `outputs/baseline_reviews/`.

| Mode | Status | Frames | Time (s) | FPS | Peak RAM | Peak Torch VRAM | Visual review (Role A) |
|---|---|---:|---:|---:|---:|---:|---|
| `PLAYER_DETECTION` | PASS | 750/750 | 159.0 | 4.72 | 1.84 GB | 791 MB | Clean players/GK/ref; `ball` class has false positives on white socks/boots |
| `BALL_DETECTION` | PASS | 750/750 | 616.5 | 1.22 | 1.68 GB | 434 MB | Much cleaner via 640×640 `InferenceSlicer` + `BallTracker`; very slow, drops on occlusion |
| `PITCH_DETECTION` | PASS | 750/750 | 67.9 | 11.05 | 1.92 GB | 438 MB | Strong near penalty boxes; midfield views have collinear halfway-line keypoints |
| `PLAYER_TRACKING` | PASS | 750/750 | 156.3 | 4.80 | 1.91 GB | 791 MB | Clean overlays; severe fragmentation (IDs >115 in 30 s) |
| `TEAM_CLASSIFICATION` | PASS | 750/750 | 353.7 | 2.12 | 1.91 GB | 960 MB | Whole-frame cluster collapse at f150; per-frame flips without track voting |
| `RADAR` | PASS | 750/750 | 413.1 | 1.82 | 1.99 GB | 1245 MB | Projects players to reasonable zones on `SNGS-060`, but spills out-of-pitch at f600 and distorts in midfield |

## 3. Multi-clip quantitative baseline telemetry (6 clips / 4,500 frames)

Measured with `scripts/measure_baseline_telemetry.py --ball-stride 10` using the exact upstream models and `sports` primitives without modifying upstream code. Full JSON in `benchmarks/baseline_telemetry.json`. Upstream `SoccerPitchConfiguration` assumes 120×70 m (not measured stadium size).

| Clip | Group | Mean Players | Ball Cov (stride 10) | Unique Tracks | Median Track (f) | Team Flip % | Mean KPs | Min KPs | Homog OK % | Fail Frames | Reproj Med (px) | Out-of-Pitch % | Step Jump >2m/f % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SNGS-021` | demo | 16.56 | 54.7% | 107 | 22.0 | 4.47% | 8.27 | 0 | 99.20% | 6 | 15.83 | 2.15% | 12.16% |
| `SNGS-060` | demo | 17.00 | 92.0% | 101 | 24.0 | 3.34% | 9.81 | 6 | 100.00% | 0 | 11.71 | 0.38% | 2.68% |
| `SNGS-078` | demo | 13.62 | 68.0% | 100 | 38.0 | 6.29% | 9.09 | 0 | 93.20% | 51 | 15.44 | 2.69% | 12.09% |
| `SNGS-097` | demo | 15.98 | 57.3% | 86 | 33.5 | 2.02% | 10.03 | 2 | 99.60% | 3 | 15.21 | 2.75% | 8.77% |
| `SNGS-187` | demo | 17.40 | 49.3% | 54 | 122.0 | 1.49% | 9.42 | 0 | 93.87% | 46 | 14.73 | 0.76% | 8.15% |
| `SNGS-040` | challenge | 17.03 | 25.3% | 98 | 36.0 | 6.41% | 9.88 | 0 | 97.87% | 16 | 15.42 | 3.42% | 19.62% |

## 4. Root-cause diagnosis (baseline strengths vs bottlenecks)

1. **Bottleneck #1 — Camera Calibration & Homography (Critical):**
   - Upstream `render_radar` calls `ViewTransformer` with zero `<4` keypoint guard → **5 of 6 broadcast clips** (`SNGS-021`, `040`, `078`, `097`, `187`) have 3–51 frames with `<4` keypoints where unchanged upstream `run_radar` crashes.
   - `ViewTransformer` uses raw `cv2.findHomography` (no RANSAC, no confidence filter, no geometric/condition-number check, no temporal smoothing/recovery) → median reprojection error **11.7–15.8 px** and physically impossible `>2 m/frame` (>180 km/h) player jumps on **2.7–12.2%** of demo steps and **19.6%** on challenge shadow footage.
2. **Bottleneck #2 — Multi-Object Tracking Fragmentation:**
   - ByteTrack without Camera Motion Compensation produces **54–107 unique tracks** in 30 s (median duration 0.9–1.5 s on 5/6 clips) under broadcast pan/zoom.
3. **Bottleneck #3 — Ball Detection Coverage & Speed:**
   - Tiled `InferenceSlicer` runs at **1.22 FPS** and coverage drops from **92%** (`SNGS-060`) to **49–68%** on other demos and **25.3%** under harsh stadium shadow (`SNGS-040`).
4. **Bottleneck #4 — Team Classification Stability:**
   - Per-frame independent `SigLIP + stochastic UMAP + KMeans` on full bbox crops (with grass/shadow) causes **1.5–6.4%** per-frame team flips on the same `track_id` and occasional whole-frame cluster collapse.
5. **Strengths to keep:**
   - Player/goalkeeper/referee detector (`football-player-detection.pt` @ imgsz 1280) has 100% frame coverage, strong recall, and zero spectator false positives.
   - Pitch keypoint detector (`football-pitch-detection.pt`) runs at 11.05 FPS and averages 8.3–10.0 keypoints/frame — strong enough to build a robust RANSAC + validation + temporal-recovery calibration engine on top of before considering heavier external calibration models.

## 5. Phase 02 Upgraded Pipeline Benchmark (`TASK-P02-07`, 2026-12-01)

Full 5-clip sequential CUDA benchmark (`benchmarks/p02_upgraded_benchmark.json`, `--engine upgraded --half`, RTX 3050 6 GB, peak torch VRAM **1,387 MB**, `0` schema violations, Phase 01 baseline JSONs untouched):

| Clip | FPS (P01 → P02-07) | Valid Cal % (P01 → OBS+EST) | ValFail | Step >2m/f (P01 → P02-07) | Out-of-Pitch (P01 → P02-07) | Raw BT → Canon (Stitched) | Team Flip % (P01 → P02-07) | SigLIP Skip % |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `SNGS-060` | 1.81 → **3.58** | 100.00% → **100.00%** | 0 | 2.68% → **2.08%** | 0.38% → 0.82% | 101 → **99** (+2) | 3.34% → **0.04%** | 93.6% |
| `SNGS-097` | 1.73 → **2.53** | 99.60% → **100.00%** | 0 | 8.77% → **6.77%** | 2.75% → 4.82% | 85 → **83** (+2) | 2.02% → **0.02%** | 94.2% |
| `SNGS-078` | 2.02 → **2.59** | 93.20% → **97.07%** | 1 | 12.09% → **9.77%** | 2.69% → 3.57% | 102 → **96** (+7) | 6.29% → **0.05%** | 91.5% |
| `SNGS-187` | 1.60 → **2.09** | 93.87% → **97.73%** | 0 | 8.15% → **5.07%** | 0.76% → 1.01% | 56 → **52** (+4) | 1.49% → **0.03%** | 95.9% |
| `SNGS-040` | 1.92 → 1.52 | 97.87% → **98.67%** | 0 | 19.62% → **13.68%** | 3.42% → **2.29%** | 107 → **103** (+4) | 6.41% → **0.03%** | 93.2% |

## 6. SoccerNet SN-GSR-2024 Ground-Truth Evaluation (`TASK-P03-01`, 2026-12-01)

100% CPU ground-truth evaluation of `outputs/unified_p02_v2/*/frames.jsonl` against paired `Labels-GameState.json` (`benchmarks/gsr_ground_truth_eval.json`, 3,750 labeled frames):

| Clip | Det People F1 | Tracking IDF1 / IDSW | Team True Acc % | Ball F1 (OBS / +EST) | Pitch MAE 105×68 (m) | Pitch Med / P90 (m) | Raw 120×70 MAE (m) | Cleaned MAE (m) |
|---|---:|---|---:|---|---:|---:|---:|---:|
| `SNGS-060` | 0.917 | 0.711 / 79 | 97.0% | 0.456 / 0.437 | 4.84 | 4.85 / 7.09 | 6.00 | 4.83 |
| `SNGS-097` | 0.912 | 0.637 / 75 | 82.6% | 0.278 / 0.320 | 9.16 | 6.51 / 16.91 | 9.75 | 8.39 |
| `SNGS-078` | 0.880 | 0.514 / 96 | 86.3% | 0.583 / 0.634 | 17.61 | 6.50 / 60.95 | 19.83 | 16.17 |
| `SNGS-187` | 0.913 | 0.645 / 94 | 82.1% | 0.229 / 0.276 | 20.11 | 14.64 / 52.81 | 20.57 | 19.02 |
| `SNGS-040` | 0.821 | 0.536 / 103 | 90.9% | 0.002 / 0.002 | 12.81 | 7.62 / 31.06 | 13.32 | 11.65 |

Key ground-truth findings: (1) YOLOv8x-pose occasionally confuses symmetric left/right penalty-box landmarks (`P90 = 52.8–61.0 m` on `SNGS-187`/`SNGS-078`), proving the need for line/camera-pose calibration (e.g. PnLCalib) in Phase 04; (2) normalizing `120×70 → 105×68 m` and `data_engine` trajectory cleaning both reduce MAE on 5/5 clips; (3) ball ROI tracking suffered a false-positive lock on `SNGS-040` (`F1 = 0.002`).

### Phase 04 `TASK-P04-01` Ground-Truth Update (`benchmarks/gsr_ground_truth_eval_p04.json`, FIFA 105×68 + Teleport Guard + Ball Bounds/Static Guard)

| Clip | FPS | Pitch 105×68 MAE (P02 → P04) | Med / P90 (P04, m) | Cleaned MAE (P04, m) | Ball OBS+EST F1 (P02 → P04) | Team Acc % (P04) |
|---|---:|---:|---:|---:|---:|---:|
| `SNGS-060` | 3.70 | 4.84 → 5.15 m | 5.31 / 7.62 | 5.15 | 0.437 → 0.423 | 96.9% |
| `SNGS-097` | 2.54 | 9.16 → **7.37 m** | **5.38 / 14.12** | **7.07** | 0.320 → **0.328** | **84.2%** |
| `SNGS-078` | 2.84 | 17.61 → 18.46 m | 8.06 / 60.85 | 17.25 | 0.634 → **0.656** | 86.3% |
| `SNGS-187` | 2.36 | 20.11 → **19.03 m** | **13.54** / 55.00 | **18.26** | 0.276 → 0.276 | 82.1% |
| `SNGS-040` | 1.76 | 12.81 → **12.06 m** | **7.48 / 27.31** | **11.10** | 0.002 → 0.002 | **94.1%** |

### Phase 04 `TASK-P04-02` PnLCalib 3D Point-and-Line Calibration (`benchmarks/gsr_ground_truth_eval_pnlcalib.json`, `--calibrator pnlcalib --calib-stride 1 --half`)

| Clip | FPS | Valid Cal % | Pitch MAE: P02 → P04-YOLO → **PnLCalib** | Med / P90 (m) | Cleaned MAE (m) | Out-of-Pitch % | Ball Pitch MAE (m) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SNGS-060` | 1.54 | **99.87%** | 4.84 → 5.15 → **0.645 m** | **0.453 / 1.368** | **0.552** | **0.02%** | **0.722** | 1,866 MB |
| `SNGS-097` | 1.07 | **100.00%** | 9.16 → 7.37 → **0.662 m** | **0.476 / 1.380** | **0.560** | **0.04%** | **1.187** | 1,866 MB |
| `SNGS-078` | 1.14 | **99.87%** | 17.61 → 18.46 → **0.795 m** | **0.577 / 1.462** | **0.706** | **0.24%** | **0.933** | 1,866 MB |
| `SNGS-187` | 0.91 | **94.53%** | 20.11 → 19.03 → **0.711 m** | **0.507 / 1.221** | **0.637** | **0.63%** | **0.950** | 1,866 MB |
| `SNGS-040` | 0.69 | **100.00%** | 12.81 → 12.06 → **0.946 m** | **0.650 / 1.770** | **0.832** | **0.23%** | 2.474 | 1,866 MB |

## 7. Historical notes

- Earlier 18 SoccerTrack preflights (`benchmarks/soccertrack_baseline_attempts.json`) and 6 DFL preflights (`benchmarks/phase01_baseline.json`) were recorded before the local-evaluation checkpoint gate was lifted and are retained as historical evidence only.
- Earlier SoccerTrack GT-crop `TeamClassifier` diagnostic (`benchmarks/team_features_real.json`) remains separate from the Main Broadcast Camera baseline.


## Phase 02 TASK-P02-05 comparison — 2026-12-01

Five upgraded FP16 CUDA runs completed 750/750 frames each with exit 0 and no schema violations. Original baseline telemetry is unchanged. Detailed source rows, after samples and comparison caveats: `benchmarks/p02_upgraded_benchmark.json`; full report: `docs/TASK_REPORT.md`.

| Clip | FPS before → after | Seconds before → after | After VRAM MB | SigLIP skip % | Executed/skipped | Known team % |
|---|---|---|---|---|---|---|
| SNGS-060 | 1.811 → 3.524 | 414.11 → 212.84 | 1386.7 | 93.57 | 710/10330 | 98.28 |
| SNGS-097 | 1.734 → 2.354 | 432.45 → 318.54 | 1386.7 | 94.08 | 616/9789 | 98.36 |
| SNGS-078 | 2.020 → 2.264 | 371.27 → 331.21 | 1386.7 | 91.30 | 704/7391 | 97.50 |
| SNGS-187 | 1.603 → 2.343 | 467.86 → 320.08 | 1386.7 | 95.56 | 537/11549 | 98.88 |
| SNGS-040 | 1.915 → 1.846 | 391.64 → 406.31 | 1386.7 | 93.09 | 713/9603 | 98.02 |

| Clip | Reproj px before → after | Out-of-pitch % before → after | Steps >2m % before → after | Team flips % before → after | After cal O/E/M % |
|---|---|---|---|---|---|
| SNGS-060 | 11.71 → 3.66 | 0.38 → 1.90 | 2.68 → 8.60 | 3.340 → 0.009 | 97.87/0.00/2.13 |
| SNGS-097 | 15.21 → 3.56 | 2.75 → 5.77 | 8.77 → 19.07 | 2.020 → 0.020 | 68.67/0.40/30.93 |
| SNGS-078 | 15.44 → 3.43 | 2.69 → 6.80 | 12.09 → 18.65 | 6.290 → 0.051 | 69.87/1.33/28.80 |
| SNGS-187 | 14.73 → 3.70 | 0.76 → 1.92 | 8.15 → 12.26 | 1.490 → 0.042 | 42.13/0.53/57.33 |
| SNGS-040 | 15.42 → 3.45 | 3.42 → 8.00 | 19.62 → 24.98 | 6.410 → 0.020 | 86.80/0.67/12.53 |

| Clip | Before ball observed % (stride 10) | After observed % | After estimated % | After missing % | After ROI % | ROI/fullscan frames |
|---|---|---|---|---|---|---|
| SNGS-060 | 92.00 | 57.73 | 38.27 | 4.00 | 95.87 | 719/31 |
| SNGS-097 | 57.33 | 35.60 | 47.47 | 16.93 | 82.93 | 622/128 |
| SNGS-078 | 68.00 | 52.27 | 33.33 | 14.40 | 85.47 | 641/109 |
| SNGS-187 | 49.33 | 27.73 | 46.13 | 26.13 | 73.73 | 553/197 |
| SNGS-040 | 25.33 | 13.60 | 45.60 | 40.80 | 59.07 | 443/307 |

Calibration is **not accepted as improved**: observed/estimated coverage decreased, and >2m steps increased on every clip. Whole-pitch horizon checks explain nearly all VALIDATION_FAILED replays; validation was retained. Lower inlier reprojection is conditional on acceptance. Before ball uses stride 10 while after is dense; estimated availability is not detection coverage. Before VRAM is unavailable per clip, and timing/precision boundaries differ; see task report. SNGS-040 runtime regressed. No ground-truth accuracy claim.
