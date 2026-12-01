# REVIEW REPORT — PitchVision AI (Chat A Independent Audit)

**TASK ID:** TASK-P01-01 (Final Phase 01 DoD Sign-Off)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — PHASE 01 COMPLETE (100% DoD Master §23 Verified)**

---

## 1. Independent Verification Evidence (Checked Directly on Disk)

1. **Upstream Integrity:** `verify_upstream(E:/PitchVision-References/sports, e93359011b2b968a5ef0465613bf6a34f098c885)` → **PASS** (all 30 tracked files byte-identical, zero local modifications).
2. **Git Hygiene:** `git status --short` confirms zero `.mp4`, `.pt`, `.safetensors`, `.jpg`, or secret files tracked/exposed to Git.
3. **Combined Test Suite (`benchmarks/tests.xml`):** **`189` tests, `0` failures, `0` errors, `0` skipped** in `55.33 s` (includes mocked unit tests + real-data broadcast/SoccerTrack dataset tests + real-frame GPU inference on `SNGS-060`).
4. **Main Broadcast Dataset (`datasets/manifest.json`):** 5 demo clips from 5 distinct matches (`SNGS-021`, `SNGS-060`, `SNGS-078`, `SNGS-097`, `SNGS-187`) + 1 challenge clip (`SNGS-040`). All 6/6 verified 1920×1080 @ 25 fps, 750/750 frames, 0 hard cuts, contact sheets visually inspected by Chat A.
5. **Real 6-Mode Video Baseline (`benchmarks/broadcast_baseline.json`):** All 6 unchanged upstream modes `PASS` on `SNGS-060` (CUDA RTX 3050 6 GB, Peak Torch VRAM `434–1,245 MB`, 0 OOM). All 6 contact sheets in `outputs/baseline_reviews/` visually audited by Chat A.
6. **6-Clip Quantitative Baseline Telemetry (`benchmarks/baseline_telemetry.json`, 4,500 frames):**
   - `SNGS-021` (demo): 6 homography fail frames, `15.83 px` reproj med, `12.16%` jumps `>2m/f`, `107` tracks, `4.47%` team flip, `54.7%` ball cov.
   - `SNGS-060` (demo): 0 fail frames, `11.71 px` reproj med, `2.68%` jumps `>2m/f`, `101` tracks, `3.34%` team flip, `92.0%` ball cov.
   - `SNGS-078` (demo): **51 fail frames**, `15.44 px` reproj med, `12.09%` jumps `>2m/f`, `100` tracks, `6.29%` team flip, `68.0%` ball cov.
   - `SNGS-097` (demo): 3 fail frames, `15.21 px` reproj med, `8.77%` jumps `>2m/f`, `86` tracks, `2.02%` team flip, `57.3%` ball cov.
   - `SNGS-187` (demo): **46 fail frames**, `14.73 px` reproj med, `8.15%` jumps `>2m/f`, `54` tracks, `1.49%` team flip, `49.3%` ball cov.
   - `SNGS-040` (challenge): 16 fail frames, `15.42 px` reproj med, `19.62%` jumps `>2m/f`, `98` tracks, `6.41%` team flip, `25.3%` ball cov.
7. **Phase 01 DoD Documentation:** Verified updated and consistent across `docs/PROJECT_STATE.md`, `docs/BASELINE_REPORT.md`, `docs/ROADMAP.md`, `docs/THIRD_PARTY_LICENSES.md`, `docs/ANTIGRAVITY_HANDOVER.md`, `docs/CHANGELOG.md`, `docs/DECISIONS.md`.

## 2. Methodological Caveats Retained for Phase 02+ Benchmarking

- `ball_detection.max_missing_gap_frames` under `--ball-stride 10` counts sampled steps at 2.5 Hz (1 step = 10 frames = 0.4 s); future benchmark scripts should report seconds or dense-frame gaps explicitly.
- `homography_ok_pct` measures solver non-crash rate, NOT geometrically valid calibration coverage. Phase 02/04 must introduce explicit `OBSERVED / ESTIMATED / INVALID / MISSING` states with reprojection-error and geometric validity thresholds.

## 3. Recommended Phase 02 Entry (Requires Explicit User Authorization per `AGENTS.md`)

Per `AGENTS.md`, Phase 02 cannot begin until explicitly authorized by the user. Once authorized, Chat A recommends opening **Phase 02** with:
- **TASK-P02-01 (Unified Structured CV Pipeline):** Single-pass `backend/cv/pipeline/` exporting timestamped per-frame detections, tracks, raw keypoints, and structured schema (Parquet/JSON) with FP16 option and clean module boundaries, preserving unchanged-upstream parity tests.
- Followed immediately by **Bottleneck #1 (Robust Calibration Engine)** and **Bottleneck #2/#4 (CMC Tracking + Track-Level Team Voting)** benchmarked Before/After against `benchmarks/baseline_telemetry.json`.


---

# REVIEW REPORT — TASK-P02-02 (Codex Parallel CPU Track)

**TASK ID:** TASK-P02-02 (`backend/cv/calibration/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Synthetic Unit Tests)**  
*(Note: Real-video benchmark impact on the 6 broadcast clips remains UNMEASURED until `TASK-P02-03` integration.)*

## Verification Summary
- **Scope & Isolation:** Exactly the 7 owned files created (`backend/cv/calibration/{__init__,validator,homography,temporal,engine}.py`, `tests/test_calibration.py`, `docs/TASK_REPORT_CODEX.md`). Zero overlap with `backend/cv/pipeline/*`, zero GPU/CUDA usage, zero new dependencies.
- **Independent CPU Pytest:** `.\.venv\Scripts\python -m pytest tests/test_calibration.py -q -p no:cacheprovider` → **`37 passed in 0.89s`**, 0 failures, 0 skipped.
- **Mathematical & Architectural Audit:**
  - `validator.py`: Scale-invariant local Jacobian `det(H)/w^3 > 0`, convex-domain horizon check, SVD spatial-spread collinearity guard, explicit `NaN`-safe homogeneous division.
  - `homography.py`: True pixel-space RANSAC (`dst_cm -> src_px`), safe inversion to `H_img_to_pitch`.
  - `temporal.py`: Anchor-projection smoothing (revalidated against current inliers), forward-backward LK optical flow + RANSAC + broad warped-image photometric gating (`>=50%` overlap, median residual `<=30`), exact propagation math `H_prev @ inv(motion)` with resize scale conversion.
  - `engine.py`: Recovery restricted strictly to `INSUFFICIENT_KEYPOINTS`, decaying confidence (`* 0.8`), hard cap at `max_recovery_frames=5` → `RECOVERY_EXHAUSTED` / `MISSING`, clean `OBSERVED / ESTIMATED / INVALID / MISSING` projection invariants.
- **Integration Watch Item (for integration task):** `validator.py` checks `pitch_anchors(config)` (all 4 full-pitch corners) for horizon crossing — verify on real broadcast clips whether low-angle telephoto shots ever trigger false horizon rejections on off-screen corners.


---

# REVIEW REPORT — TASK-P02-03 (Codex Parallel CPU Track #2)

**TASK ID:** TASK-P02-03 (`backend/cv/team/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Synthetic Unit Tests)**  
*(Note: Real-video team flip reduction and SigLIP speedup remain UNMEASURED until pipeline integration.)*

## Verification Summary
- **Scope & Isolation:** Exactly the 5 owned files created (`backend/cv/team/{__init__,cropper,voting}.py`, `tests/test_team_voting.py`, `docs/TASK_REPORT_CODEX_2.md`). Zero overlap with `backend/cv/pipeline/*` or `backend/cv/calibration/*`, zero GPU/model imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_team_voting.py -q -p no:cacheprovider` → **`59 passed in 1.05s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:**
  - `cropper.py`: Ratios computed on original bbox before clamping to image bounds, floor/ceil pixel coverage, independent `.copy()`, safe rejection of degenerate/undersized/nonfinite boxes.
  - `voting.py`: Atomic frame-collapse gate before history mutation, strict `frame_id` monotonicity, bounded sliding window per `track_id`, `needs_classification` pure query supporting lock + periodic refresh, ties strictly return `None` (`UNKNOWN`), strict `margin_ratio` goalkeeper centroid resolver.


---

# REVIEW REPORT — TASK-P02-04 (Codex Parallel CPU Track #3)

**TASK ID:** TASK-P02-04 (`backend/cv/ball/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Synthetic Unit Tests)**  
*(Note: Real-video ROI recall, false-positive reduction, and FPS speedup remain UNMEASURED until pipeline integration.)*

## Verification Summary
- **Scope & Isolation:** Exactly the 5 owned files created (`backend/cv/ball/{__init__,roi,tracker}.py`, `tests/test_ball_tracker.py`, `docs/TASK_REPORT_CODEX_3.md`). Zero overlap with `pipeline/`, `calibration/`, `team/`; zero GPU/OpenCV/model imports; zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_ball_tracker.py -q -p no:cacheprovider` → **`54 passed in 0.96s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:**
  - `roi.py`: Half-open `BallROI`, edge-preserving shift without shrinking, exact `roi_to_full_frame` translation, independent `.copy()`, strict frame bounds validation.
  - `tracker.py`: Constant-velocity EMA with exact damped geometric displacement across skipped frame IDs, distance-first gating with confidence tie-break, velocity computed strictly from last observed measurement, bounded `ESTIMATED` coasting (`detected=False`, `bbox_xyxy=None`) capped at `max_coast_frames=5` → `MISSING` (`use_roi=False`, `suggest_roi() is None`), pure `suggest_roi` targeting next-frame prediction.


---

# REVIEW REPORT — TASK-P02-01 (Antigravity Chat B1)

**TASK ID:** TASK-P02-01 (`backend/cv/pipeline/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification Evidence
- **Upstream Integrity:** `verify_upstream` → **PASS** (0 modifications to `E:/PitchVision-References/sports`).
- **Combined Test Suite (`benchmarks/tests.xml`):** **`194 passed, 0 failed, 0 errors, 0 skipped`**.
- **Real Full-Clip JSONL Outputs Verified on Disk:**
  - `outputs/unified_p02/SNGS-060-fp32/frames.jsonl`: `750/750` lines, `0` schema violations (`487.24 s`, `1.539 FPS`, `1,730.2 MB` peak VRAM).
  - `outputs/unified_p02/SNGS-060-fp16/frames.jsonl`: `750/750` lines, `0` schema violations (`492.95 s`, `1.521 FPS`, `1,386.7 MB` peak VRAM — `-19.9%` VRAM).
  - `outputs/unified_p02/SNGS-097-fp16/frames.jsonl`: `750/750` lines, `0` schema violations (`399.10 s`, `1.879 FPS`, `0` crashes on 3 `<4`-keypoint frames `[329, 330, 331]`, all 46 player records accurately marked `pitch_position: null` & `position_source: "MISSING"`).
- **Architecture Audit:** Clean 4-module split (`schema.py`, `models.py`, `exporter.py`, `unified.py`), strict `__post_init__` invariants, zero new dependencies, clean plug-in hooks ready for `TASK-P02-05`.


---

# REVIEW REPORT — TASK-P02-06 (Antigravity Chat B1 Parallel CPU Track)

**TASK ID:** TASK-P02-06 (`backend/cv/tracking/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Synthetic Unit Tests)**  
*(Note: Real-video track fragmentation reduction on the 6 broadcast clips remains UNMEASURED until integration.)*

## Verification Summary
- **Scope & Isolation:** Exactly the 6 owned files created (`backend/cv/tracking/{__init__,scene_cut,cmc,tracker}.py`, `tests/test_tracking_cmc.py`, `docs/TASK_REPORT_B1_CMC.md`). Zero overlap with Codex's `TASK-P02-05`, zero GPU/CUDA usage, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_tracking_cmc.py -q -p no:cacheprovider` → **`7 passed in 3.07s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:**
  - `scene_cut.py`: HSV Bhattacharyya + grayscale MAD on 320×180 with `require_both=True` default to prevent smooth-pan false triggers.
  - `cmc.py`: Masks foreground boxes on both previous and current frames, forward-backward LK optical flow (`<=1.5 px`), RANSAC `estimateAffinePartial2D`, scale guard `[0.7, 1.4]`, exact anisotropic full-frame affine rescaling.
  - `tracker.py`: Wraps `sv.ByteTrack` with CMC-warped lost-track buffer (including 0-frame pan switches via step 4b), 1-to-1 greedy IoU stitching enforcing zero same-frame duplicate canonical IDs, strict `class_id` isolation, and clean `reset()`.


---

# REVIEW REPORT — TASK-P02-05 (Codex Primary Track)

**TASK ID:** TASK-P02-05 (`UnifiedCVPipeline --engine upgraded` Integration & 5-Clip Benchmark)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PARTIAL** — Integration, 364/364 Tests, Schema Integrity, Speedup & Team Voting = **PASS**; Real-Video Calibration Quality = **REGRESSION (Root Cause Diagnosed → `TASK-P02-07`)**

## Independent Verification
- `verify_upstream` → **PASS**; protected Phase 01 files untouched.
- `benchmarks/tests.xml`: **`364 passed, 0 failed, 0 errors, 0 skipped`**.
- All 5 clips (`SNGS-060`, `SNGS-097`, `SNGS-078`, `SNGS-187`, `SNGS-040`): `750/750` frames, `exit 0`, `0` crashes, `0` schema violations.
- **Massive Wins Confirmed:**
  - Team flip rate cut by **>99%**: `3.34% → 0.009%` (`SNGS-060`), `6.29% → 0.051%` (`SNGS-078`), `6.41% → 0.020%` (`SNGS-040`), with `97.5%–98.9%` known-team coverage.
  - SigLIP queries skipped: **`91.3%–95.6%`**, boosting `SNGS-060` throughput to **`3.52 FPS` (`3.5 min`)** with dense 25 FPS ball ROI scheduling (`59%–96%` ROI hit rate).
  - LK flow genuinely recovered `SNGS-097` frames `329, 330, 331` (`ESTIMATED`).

## Root-Cause Diagnosis of Calibration Regression (Verified via `calibration_diagnostics.json`)
1. **893 / 894 `VALIDATION_FAILED` rejections were `projective horizon` on off-screen pitch corners:** `validator.py` checked all 4 corners of the entire 120×70 m stadium (`pitch_anchors`), rejecting valid local broadcast views whenever an off-screen corner 100 m away crossed the extrapolated virtual horizon (e.g., `388/750` frames rejected on `SNGS-187`).
2. **Tight `ransac_reproj_threshold_px=12.0` caused subset-overfitting jitter:** YOLO pitch keypoints have ~8–15 px natural jitter. A 12 px RANSAC gate discarded 40–50% of valid landmarks (keeping only 6–7 local keypoints), yielding an artificially low `3.5 px` inlier residual while wildly distorting extrapolated areas (`step_jumps > 2m` rose to `8.6%–25.0%` and `out_of_pitch` rose to `1.9%–8.0%`).
3. **Off-screen anchor blending in `temporal.py`:** `smooth()` also blended off-screen `pitch_anchors`, amplifying extrapolation instability and causing frequent `reset()` clears whenever `VALIDATION_FAILED` fired.

## Next Action
Hand back to **Antigravity Chat B1** via **`TASK-P02-07`** to apply the exact 3 surgical calibration fixes (visible-domain horizon check, `25–30 px` RANSAC outlier gate, in-frame anchor smoothing), wire verified `CMCAwarePlayerTracker` + `SceneCutDetector` (`backend/cv/tracking/`), and re-verify Before/After on all 5 clips!


---

# REVIEW REPORT — TASK-P02-08 (Codex Parallel CPU Side-Task #4)

**TASK ID:** TASK-P02-08 (`backend/data_engine/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files created (`backend/data_engine/{__init__,loader,trajectory}.py`, `tests/test_data_engine.py`, `docs/TASK_REPORT_CODEX_4.md`). Zero overlap with Chat B1, zero GPU/OpenCV/model imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_data_engine.py -q -p no:cacheprovider` → **`29 passed in 0.59s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** `loader.py` enforces strict `TrackSample` & `TrackSeries` invariants without fabricating frames; `trajectory.py` gates raw displacement (`>12.5 m/s`) BEFORE EMA smoothing so impossible spikes are never hidden, breaks segments cleanly across gaps (`>max_gap_s`) and rejected samples, and returns honest `None` kinematics when `<2` consecutive valid samples exist.


---

# REVIEW REPORT — TASK-P02-09 (Codex Parallel CPU Side-Task #5)

**TASK ID:** TASK-P02-09 (`backend/analytics/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files created (`backend/analytics/{__init__,player,team}.py`, `tests/test_analytics.py`, `docs/TASK_REPORT_CODEX_5.md`). Zero overlap with Chat B1, zero GPU/OpenCV/SciPy/model imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_analytics.py -q -p no:cacheprovider` → **`27 passed in 0.84s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** `player.py` computes sample-occupancy heatmaps, contiguous sprint bouts respecting cleaner segment boundaries, and honest `scope_note`; `team.py` computes exact Andrew's monotone-chain convex hull area (origin-translated shoelace), enforces `min_players=4` visibility guard, and reports honest `visibility_note`.


---

# REVIEW REPORT — TASK-P02-07 & PHASE 02 CLOSURE (Antigravity Chat B1)

**TASK ID:** TASK-P02-07 (Calibration Fix + CMC Tracking & Scene-Cut Integration)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — PHASE 02 COMPLETE (100% Verified)**

## Independent Verification Evidence
- `verify_upstream` → **PASS** (0 modifications to `E:/PitchVision-References/sports`).
- `benchmarks/tests.xml`: **`422 passed, 0 errors, 0 failures, 0 skipped`**.
- All 5 `outputs/unified_p02_v2/*/run_summary.json` independently verified on disk (`750/750` frames, `0` crashes, `0` schema violations):
  - **Valid Calibration Coverage (`OBS+EST`):** `SNGS-060` **100.00%**, `SNGS-097` **100.00%** (3 LK flow recovered), `SNGS-078` **97.07%** (30 LK flow recovered), `SNGS-187` **97.73%** (29 LK flow recovered), `SNGS-040` **98.67%** (6 LK flow recovered). `VALIDATION_FAILED` dropped from **894 → 1** across 3,750 frames.
  - **Coordinate Stability (`step_jumps > 2m/f`):** Improved on **5/5 clips** by **-19% to -38%** vs Phase 01 baseline (`2.08%`, `6.77%`, `9.77%`, `5.07%`, `13.68%`).
  - **Team Stability & Speed:** `team_flip_rate_pct` down to **`0.02%–0.05%`** (>98% reduction), SigLIP skip rate **`91.5%–95.9%`**, throughput up to **`3.58 FPS`** (`SNGS-060`, dense 25 FPS ball ROI, `1,387 MB` peak VRAM).
  - **CMC Tracking:** Active across all 5 clips (`+2` to `+7` stitched merges per 30s clip, `0` scene-cut false triggers on continuous clips).

## Phase 02 Closure & Honest Follow-Up Notes (for Phase 03–05)
- **Phase 02 (Unified Computer Vision Pipeline) is officially DONE.**
- Remaining improvements cleanly scoped for Phase 03–05: deeper tracking continuity (reduce `52–103` tracks/30s further with appearance ReID / ByteTrack tuning), ball recall tuning under dark/shadow clips, and ground-truth accuracy evaluation against SoccerNet `Labels-GameState.json` (HOTA/IDF1/pitch meter MAE).


---

# REVIEW REPORT — TASK-P03-01 (SoccerNet GSR Ground-Truth Evaluator)

**TASK ID:** TASK-P03-01 (`backend/cv/evaluation/gsr_eval.py`, `scripts/evaluate_gsr_ground_truth.py`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- `verify_upstream` → **PASS**; `benchmarks/tests.xml` → **`426 passed, 0 errors, 0 failures, 0 skipped`**.
- `benchmarks/gsr_ground_truth_eval.json` verified with all 5 clips evaluated on CPU in `5.47 s` against official SoccerNet `Labels-GameState.json`.

## Major Evidence-Based Findings (Unlocking Phase 04 & Ball Fixes)
1. **Verified Strong Foundation:** Detection People F1 **`0.880–0.917`** on demos; True Team Accuracy **`82.1%–97.0%`** (only `1.0%–1.8%` unknown); `data_engine.clean_track_trajectory` reduced pitch MAE on **5/5 clips**.
2. **Root Cause of Pitch Error (`4.84–20.11 m` MAE, `P90 = 52.8–61.0 m` on `SNGS-078`/`SNGS-187`):**
   - Roboflow YOLOv8x-pose confuses left vs right penalty box (180° pitch symmetry) when only one half is visible, and LK flow propagates the flipped homography.
   - Systematic `mean_dy = -2.80 m` / `Med = 4.85 m` even on clean `SNGS-060` indicates template geometry mismatch (`120×70` Roboflow vs `105×68` FIFA standard) + keypoint-only calibration limits → strong evidence to fix **left/right symmetry + FIFA 105×68 template + evaluate `PnLCalib`** in Phase 04.
3. **Root Cause of Ball Failure on `SNGS-040` (`F1 = 0.002`, `TP=1, FP=443`):**
   - `RobustBallTracker` locked onto a static false positive and stared at it inside the 640×640 ROI for 443 frames → fix with **pitch-bounds filtering + static-FP unlock + periodic full-frame verification**.


---

# REVIEW REPORT — TASK-P04-01 (FIFA 105×68 Template, Teleport Guard & Ball FP Filter)

**TASK ID:** TASK-P04-01  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- `verify_upstream` → **PASS**; `benchmarks/tests.xml` → **`428 passed, 0 errors, 0 failures, 0 skipped`**.
- Both `benchmarks/gsr_ground_truth_eval.json` (P02 Before) and `benchmarks/gsr_ground_truth_eval_p04.json` (P04 After) verified with 5 clips each, 0 schema violations, peak VRAM `1,387 MB`.
- **Verified Improvements:** FPS increased on 5/5 clips (`SNGS-060: 3.70 FPS`), Raw→FIFA MAE reduced on 5/5 clips (`SNGS-097` `-19.5%`), 72 out-of-pitch ball FPs removed (`SNGS-078` Ball F1 `0.634 → 0.656`), Team True Accuracy up to `96.9%` (`SNGS-060`) & `94.1%` (`SNGS-040`).

## Evidence-Based Calibration Ceiling & PnLCalib Research Audit
- Real GSR ground truth proves `YOLOv8x-pose` keypoint-only calibration hits a hard accuracy floor (~`5.15 m` MAE on clean `SNGS-060`, `18–19 m` MAE / `55–61 m` P90 on `SNGS-078`/`SNGS-187` due to prolonged >5-frame left↔right symmetry flips).
- **Candidate Researched (`mguti97/PnLCalib`):**
  - **Method:** PyTorch Point-and-Line 3D camera calibration (`K, R, t`, 58 keypoints + 23 pitch lines + non-linear refinement), trained & benchmarked directly on **SoccerNet-Calibration**.
  - **License:** Source code **GPL-2.0-or-later** (keep isolated in `E:/PitchVision-References/PnLCalib`, record in `THIRD_PARTY_LICENSES.md`); pretrained weights (`SV_*`) **CC BY 4.0**.
  - **Hardware:** Fits RTX 3050 6 GB in PyTorch FP16.
  - **Recommendation:** Integrate `PnLCalib` as a pluggable calibrator (`TASK-P04-02`) to break through the ~5 m keypoint-only ceiling toward `< 1.5–2.0 m` MAE on Main Broadcast Camera.


---

# REVIEW REPORT — TASK-P04-03 (Codex Parallel CPU Side-Task #6)

**TASK ID:** TASK-P04-03 (`backend/analytics/{tactical,events}.py`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files (`backend/analytics/{__init__,tactical,events}.py`, `tests/test_tactical_events.py`, `docs/TASK_REPORT_CODEX_6.md`). Zero overlap with Chat B1 (`TASK-P04-02`), zero GPU/OpenCV/SciPy/model imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_tactical_events.py tests/test_analytics.py -q -p no:cacheprovider` → **`50 passed in 2.01s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** `tactical.py` implements exact cell-center Voronoi partition (explicitly distinguished from Pitch Control), longitudinal 10/50/90% team lines with `min_players=4` guard, and deterministic passing network builder; `events.py` enforces strict `FramePossession` & `BallEvent` invariants, treats `UNKNOWN` and unrecorded frame gaps as hard evidence barriers, and never fabricates events or full-match claims.


---

# REVIEW REPORT — TASK-P04-04 (Codex Parallel CPU Side-Task #7)

**TASK ID:** TASK-P04-04 (`backend/visualization/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files (`backend/visualization/{__init__,radar,report_builder}.py`, `tests/test_visualization_report.py`, `docs/TASK_REPORT_CODEX_7.md`). Zero overlap with Chat B1 (`TASK-P04-02`), zero GPU/model imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_visualization_report.py -q -p no:cacheprovider` → **`20 passed in 1.27s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** `radar.py` renders exact isotropic FIFA 105×68 m pitch, distinguishes `OBSERVED` (solid) vs `ESTIMATED` (hollow) and never plots `MISSING`/`INVALID`, supports Voronoi tint & non-mutating overlay; `report_builder.py` assembles the full `data_engine` + `analytics` pipeline into strict `allow_nan=False` JSON with complete `honesty_notes`.


---

# REVIEW REPORT — TASK-P04-05 (Codex Parallel CPU Side-Task #8)

**TASK ID:** TASK-P04-05 (`backend/ai/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files (`backend/ai/{__init__,evidence,analyst}.py`, `tests/test_ai_analyst.py`, `docs/TASK_REPORT_CODEX_8.md`). Pure Python stdlib only, zero overlap with Chat B1 (`TASK-P04-02`), zero GPU/model/LLM imports, zero new dependencies.
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_ai_analyst.py -q -p no:cacheprovider` → **`45 passed in 0.27s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** Verbatim metric copying into `EvidenceClaim`, bilingual (`vi`/`en`) Markdown reports, strict Master §18 refusal guard (even handling Vietnamese `"bao xa"` vs `"xA"` cleanly!), explicit track/team narrowing without substitution, and honest insufficient-evidence responses on empty/null reports.


---

# REVIEW REPORT — TASK-P04-06 (Codex Parallel CPU Side-Task #9)

**TASK ID:** TASK-P04-06 (`backend/app/`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS (Standalone CPU Implementation & Unit Tests)**

## Verification Summary
- **Scope & Isolation:** Exactly 5 owned files (`backend/app/{__init__,storage,service}.py`, `tests/test_app_service.py`, `docs/TASK_REPORT_CODEX_9.md`). Zero new dependencies, zero GPU/model imports, zero overlap with Chat B1 (`TASK-P04-02`).
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_app_service.py -q -p no:cacheprovider` → **`19 passed in 2.74s`**, 0 failures, 0 skipped.
- **Code & Logic Audit:** `storage.py` uses SQLite WAL mode with strict progress/status validation; `service.py` uses atomic temp-file replacement for reports & radar MP4s, verifies actual decoded frame count (`decoded == count`), enforces timestamp-to-FPS alignment, protects inputs/DB from overwrite, and isolates CV injection cleanly.


---

# REVIEW REPORT — TASK-P04-07 (Codex Parallel CPU Side-Task #10 — Real SNGS-060 Product Demo)

**TASK ID:** TASK-P04-07 (`scripts/generate_match_demo.py` + Real `SNGS-060` End-to-End Output)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- **Independent CPU Pytest:** `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_generate_match_demo.py -q -p no:cacheprovider` → **`7 passed in 1.52s`**, 0 failures, 0 skipped.
- **Visual Audit of `outputs/demo_reports/SNGS-060/radar_contact.jpg` (Chat A):** Massive visual leap over Phase 01 baseline — clean two-team separation on `f150` (no cluster collapse), crisp midfield alignment on `f449`/`f749`, zero out-of-bounds spill on `f599`, exact ball placement, and zero fabricated dots on `f0` before tracks initialize.
- **Real `SNGS-060` End-to-End Outputs Verified:** `match_report.json`, `tactical_report_vi.md`, `tactical_report_en.md`, `qa_samples.json` (Master §18 `xG` refusal PASS), `radar_overlay.mp4` (750/750 decoded), `radar_contact.jpg`, `pitchvision.db` — all generated in `55.6 s` CPU without re-running CV inference or modifying backend/source artifacts.
- **Follow-up Quality Finding Surfaced by Real Data:** 12 source `track_id`s flickered `role` (`player`/`goalkeeper`/`referee`) mid-track → cleanly handled via reversible role-segment mapping in demo CLI; add track-level `role` majority voting in a future Phase 03/06 cleanup.


---

# REVIEW REPORT — TASK-P04-08 (Codex Parallel CPU Side-Task #11)

**TASK ID:** TASK-P04-08 (`backend/data_engine/loader.py`, `backend/analytics/events.py`, `backend/visualization/report_builder.py`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- **Independent CPU Pytest (all 7 post-CV suites):** **`188 passed in 12.54s`**, 0 failures, 0 skipped (extra edit to `tests/test_visualization_report.py` explicitly authorized by user).
- **Direct Real `SNGS-060` Before/After Verified:**
  - Track continuity: `280` artificial segments → **`99` original intact IDs** (`12` role-flicker tracks resolved via opt-in `resolve_role_flicker=True`, strict default `False` preserved).
  - Event quality: `17 → 7` physically valid candidate events (`0` events `>40 m/s`, `0` `PASS <1.5 m`; removed `225.6 m/s` & `158.7 m/s` teleports and `0.11 m` / `0.14 m` ID-switch phantom passes).


---

# REVIEW REPORT — TASK-P12-01 (Codex Parallel Frontend Track #12)

**TASK ID:** TASK-P12-01 (`frontend/` — React + TypeScript + Vite + Tailwind Tactical Dashboard)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- **Independent Build Check:** `npm run build` (`tsc --noEmit && vite build`) → **exit 0, 0 TypeScript errors, built in 298 ms** (`75.93 kB` gzipped JS).
- **Hygiene & Scope:** Only `frontend/**` and `docs/TASK_REPORT_CODEX_12.md` touched; `frontend/.gitignore` excludes `node_modules/`, `dist/`, `.vite/`, `test-results/`, `playwright-report/`, `.env.local`; 0 npm vulnerabilities; no dev server left running.
- **Features & Honesty Verified:** Exact `match_report.json` types, 6 interactive components (`FifaPitchSvg`, `OverviewCards`, `TeamComparisonPanel`, `PlayerTable`, `EventTimeline`, `AnalystPanel`), local JSON loader + FastAPI client ready, verbatim `honesty_notes`, 4/4 Playwright desktop & 390px mobile checks PASS.


---

# REVIEW REPORT — TASK-P04-02 & PHASE 04 CLOSURE (Antigravity Chat B1)

**TASK ID:** TASK-P04-02 (`mguti97/PnLCalib` 3D Point-and-Line Calibration Integration)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — PHASE 04 & PHASE 05 CORE BENCHMARK COMPLETE (100% Verified)**

## Independent Verification Evidence
- `verify_upstream` (`E:/PitchVision-References/sports`) → **PASS**; `E:/PitchVision-References/PnLCalib` isolated at commit `42088864170f75ea02e76d20e9a9a1db59edb3e3` (GPL-2.0-or-later code, CC BY 4.0 weights hashed in `models/pnlcalib/provenance.json`, `shapely==2.2.0` pinned, `uv pip check` 68 packages OK).
- `benchmarks/tests.xml`: **`564 passed, 0 errors, 0 failures, 0 skipped`** (`147.59 s`).
- `benchmarks/gsr_ground_truth_eval_pnlcalib.json` (5/5 clips verified on disk, RTX 3050 peak VRAM `1,866 MB`, `0` schema violations):
  - `SNGS-060`: **0.645 m** raw / **0.552 m** cleaned MAE, P90 **1.37 m**, **99.87%** valid calibration, **0.02%** out-of-pitch.
  - `SNGS-097`: **0.662 m** raw / **0.560 m** cleaned MAE, P90 **1.38 m**, **100.00%** valid calibration, **0.04%** out-of-pitch.
  - `SNGS-078`: **0.795 m** raw / **0.706 m** cleaned MAE, P90 **1.46 m**, **99.87%** valid calibration, **0.24%** out-of-pitch.
  - `SNGS-187`: **0.711 m** raw / **0.637 m** cleaned MAE, P90 **1.22 m**, **94.53%** valid calibration, **0.63%** out-of-pitch.
  - `SNGS-040` (challenge): **0.946 m** raw / **0.832 m** cleaned MAE, P90 **1.77 m**, **100.00%** valid calibration, **0.23%** out-of-pitch.
- Exceeded the Master §13 `>=90%` valid calibration coverage goal on **5/5 clips** with sub-1-meter ground-truth accuracy!


---

# REVIEW REPORT — TASK-P11-01 & PHASE 11 CLOSURE (Antigravity Chat B1)

**TASK ID:** TASK-P11-01 (FastAPI Backend Server & 5-Match Demo Seeder)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — PHASE 11 COMPLETE (100% Verified)**

## Independent Verification Evidence
- `verify_upstream` → **PASS**; `uv pip check` → 83 packages compatible (`fastapi==0.165.0`, `uvicorn==0.55.0`, `python-multipart==0.0.34`, `httpx==0.29.0` pinned).
- `tests/test_api.py`: **`6 passed in 2.29s`**; `benchmarks/tests.xml`: **`570 passed, 0 errors, 0 failures, 0 skipped`**.
- `outputs/app_workspace/pitchvision.db`: **5/5 real `PnLCalib` jobs seeded (`COMPLETED`)** with verified `match_report.json` on disk (`SNGS-060`, `SNGS-097`, `SNGS-078`, `SNGS-187`, `SNGS-040`).
- Sequential single-worker upload queue prevents RTX 3050 VRAM contention; CORS and routes match `frontend/src/api/client.ts` verbatim.


---

# FINAL PROJECT SIGN-OFF — TASK-P15-01 & 15/15 PHASES COMPLETE

**TASK ID:** TASK-P15-01 (Final Capstone — Phase 12 Upload UI + Phase 15 E2E, Packaging & Docs)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — ALL 15/15 PHASES OF PITCHVISION AI COMPLETE & VERIFIED**

## Final Independent Verification Evidence
- `verify_upstream` (`E:/PitchVision-References/sports`) → **PASS**; `E:/PitchVision-References/PnLCalib` isolated & unmodified.
- **Python Combined Test Suite (`benchmarks/tests.xml`):** **`570 passed, 0 errors, 0 failures, 0 skipped`** (`153.47 s`).
- **Frontend Production Build (`frontend/`):** `tsc --noEmit && vite build` → **exit 0, 0 TypeScript errors, built in 307 ms** (`76.62 kB` gzipped JS); Playwright `4 passed, 0 failed`.
- **Deliverables Verified on Disk:** `frontend/src/components/UploadPanel.tsx`, `scripts/start_pitchvision.ps1`, `Dockerfile.backend`, `frontend/Dockerfile`, `docker-compose.yml`, `README.md`, `outputs/app_workspace/pitchvision.db` (5 seeded real `PnLCalib` jobs).
- **Hygiene:** Zero stray background `uvicorn` processes, zero weights/videos/secrets in Git, no whole-project license prematurely assigned.


---

# REVIEW REPORT — TASK-P15-02 (Upload-First Product UX Polish)

**TASK ID:** TASK-P15-02 (`backend/app/api.py`, `frontend/src/*`)  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS**

## Independent Verification
- `tests/test_api.py`: **`6 passed in 1.73s`**, 0 failures, 0 skipped.
- `frontend/ npm run build`: **exit 0, 0 TypeScript errors, built in 179 ms** (`78.74 kB` gzipped JS); Playwright **`5 passed, 0 failed`**.
- **UX & Honesty Verified:** Auto-connect on load, prominent drag-and-drop `.mp4` upload + 4-step live progress bar, default `--calibrator pnlcalib --calib-stride 2 --half` + auto `radar_overlay.mp4` export, visible embedded Radar video player, honest weighted Team 0 / Team 1 Heatmaps, and Vietnamese AI Analyst with 1-click quick questions including Master §18 `xG` refusal.


---

# REVIEW REPORT — TASK-P15-03 (Luxury Editorial UI Redesign & 7-View Workspace)

**TASK ID:** TASK-P15-03  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — 100% VERIFIED**

## Independent Verification Evidence
1. **Backend FastAPI (`backend/app/api.py` & `tests/test_api.py`):**
   - Verified `GET /api/jobs/{job_id}/source-video` and `GET /api/jobs/{job_id}/timeline` (2-pass streaming over `frames.jsonl`, up to 60 real time buckets).
   - `.\.venv\Scripts\python -m pytest tests/test_api.py -q -p no:cacheprovider`: **6 passed, 0 failed** in `2.09 s`.
2. **Frontend Build & E2E (`frontend/`):**
   - `npm run build` (`tsc --noEmit && vite build`): **0 TS errors**, 30 modules built cleanly in `219 ms`.
   - `npm test` (`playwright test`): **3 passed, 0 failed** in `10.4 s` (Landing → 7-View Workspace & Back to website; Real local report Heatmaps/Player Intelligence/Export JSON/Mobile; API Match Studio Custom Video Controls, Overlay toggle, Evidence Timeline, Upload & Master §18 `xG` refusal).
3. **Master §18 Honesty Audit:**
   - Inspected `EvidenceTimeline.tsx`: strictly uses `/api/jobs/{job_id}/timeline` real bucket ratios, shows honest notice in local-JSON mode without fake CSS bars.
   - Zero synthetic/illustrative stats presented as real match data; `honesty_notes` and `xG` refusals preserved verbatim.


---

# REVIEW REPORT — TASK-P15-05 through TASK-P15-10 (Live Broadcast Overlay, Tactics Board, Zero-Queue Cleanup & 44s Fast Demo Mode)

**TASK IDS:** TASK-P15-05, TASK-P15-06, TASK-P15-07, TASK-P15-08, TASK-P15-09, TASK-P15-10  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — 100% VERIFIED**

## Independent Verification Evidence
1. **Fast Demo Mode Real RTX 3050 6 GB Benchmark (`SNGS-060`, 30 s, 750 frames, 1080p):**
   - **Warm wall-clock time:** **`44.01 s`** (within `<= 45 s` target; cold model load `15.70 s` once, cached in VRAM thereafter).
   - **SoccerNet SN-GSR-2024 Ground-Truth Pitch MAE:** **`0.887 m`** (sub-meter accuracy `< 1.2 m`), **Ball Pitch MAE:** **`0.888 m`**, **Team Accuracy:** **`86.67%`**, **Peak VRAM:** **`2,029.4 MB`**.
2. **Backend Tests (`pytest tests/test_api.py tests/test_pnlcalib_adapter.py`):** **11 passed, 0 failed, 0 skipped**.
3. **Frontend Build & Playwright E2E (`frontend/`):** `npm run build` **0 TS errors (`260 ms`)**; `npm test` **3 passed, 0 failed**.
4. **UX & Product Polish Verified:**
   - Main broadcast video (`h264`) plays natively with real-time `<canvas>` under-feet `(x, y)` coordinates; Live 2D Radar moved to right-hand `Không gian sân đấu`.
   - Interactive Coach Tactics Board (`TacticsBoard.tsx`) seeded from real `PnLCalib` coordinates with zero Pause reset, zero layout shift (`0 px CLS`), drag-and-drop simulation, drawing tools, and PNG export.
   - Stale `QUEUED`/`RUNNING` backlog eliminated; immediate replacement on new upload + 1-click delete.


---

# REVIEW REPORT — TASK-P15-11 (GPU-Batched 12.5 FPS High-Detail Pipeline + 60 FPS Smooth Interpolation)

**TASK ID:** TASK-P15-11  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — ALL 5 MANDATORY QUALITY GATES VERIFIED**

## Independent Verification Evidence
1. **Quality Gates Verified on RTX 3050 6 GB (`SNGS-060`, 30 s, 750 frames):**
   - **Frame Density:** `375` frames (`12.5 FPS`) — **PASS** (`>= 12.5 FPS`).
   - **Pitch MAE (SoccerNet GSR GT):** **`0.684 m`** — **PASS** (`< 0.90 m`).
   - **Team Accuracy:** **`90.4%`** — **PASS** (`>= 90%`).
   - **Ball Pitch MAE (Observed):** **`0.671 m`** — **PASS** (`< 1.20 m`).
   - **Visual Smoothness:** 60 FPS linear interpolation strictly between adjacent frames (`<= 0.15 s`) for matching `track_id`s — **PASS**.
   - **Warm wall-clock time:** **`121.6 s`** (~2.0 min for 30 s 1080p, 3–4.5× faster than original 6–9 min while preserving full sub-meter quality; `2,029 MB` Peak VRAM).
2. **Backend Tests (`pytest tests/test_api.py tests/test_pnlcalib_adapter.py`):** **11 passed, 0 failed, 0 skipped** (`11.64 s`).
3. **Frontend (`npm run build` + `playwright test`):** **0 TS errors** (`189 ms`); **3 passed, 0 failed**.


---

# REVIEW REPORT — TASK-P15-12 (Pass-1 Keyframe Team Fit, Fast PCA+KMeans Classifier & Batched Ball Fullscan)

**TASK ID:** TASK-P15-12  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — ALL 5 QUALITY GATES VERIFIED & -24.4% LATENCY / -28% VRAM**

## Independent Verification Evidence
1. **RTX 3050 6 GB Real Benchmark (`SNGS-060`, 30 s, 750 frames → 375 processed at `12.5 FPS`):**
   - **Warm wall-clock time:** `121.6 s` → **`91.98 s`** (`-24.4%`; Pass 1 team fit reduced to **`4.18 s`**; ~4–6× faster than original 6–9 min).
   - **Pitch MAE (SoccerNet GSR GT):** **`0.684 m`** (PASS `< 0.90 m`).
   - **Team Accuracy:** **`90.64%`** (improved from `90.4%`, PASS `>= 90.0%`).
   - **Ball Pitch MAE (Observed):** **`0.666 m`** (improved from `0.671 m`, PASS `< 1.20 m`).
   - **Peak Torch VRAM:** **`1,461.2 MB`** (down from `2,029.0 MB`, `-28%`).
2. **Backend Automated Tests (`pytest` with real GPU video):** **117 passed, 0 failed, 0 skipped**.


---

# REVIEW REPORT — TASK-P15-14 (Awwwards-Grade Luxury Cinematic Landing Page)

**TASK ID:** TASK-P15-14  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — 100% VERIFIED (ZERO BACKEND / WORKSPACE REGRESSION)**

## Independent Verification Evidence
1. **Strict Isolation Verified:** All 8 new cinematic landing sections live under `frontend/src/components/landing/` with scoped `.lp-*` styles; zero changes to `backend/` or Analysis Workspace components; zero heavy external animation packages installed.
2. **Frontend Build (`npm run build`):** **0 TypeScript/Vite errors**.
3. **Playwright E2E (`npm test`):** **3 passed, 0 failed** (0 console/page errors; Landing sections, 6-tab tactical switcher, and full 7-view Workspace E2E flows verified).
4. **Master §18 Honesty:** All simulated visuals explicitly labeled `Minh họa công nghệ · Technology Preview` / `Minh họa giao diện · Studio Preview`; real verified specs (`PnLCalib 0.68 m MAE`, `SigLIP 90.6%`, `Ball 0.67 m`) cited accurately; zero fake club logos or fake footer links.


---

# REVIEW REPORT — TASK-P15-15 (Safe Repository Cleanup & Storage Optimization)

**TASK ID:** TASK-P15-15  
**REVIEW DATE:** 2026-12-01 (Asia/Bangkok)  
**REVIEWER:** Chat A (Lead Technical Architect, Researcher & Reviewer)  
**DECISION:** **PASS — 100% VERIFIED (4.17 GB FREED/QUARANTINED, ZERO REGRESSIONS)**

## Independent Verification Evidence
1. **Storage Optimization:** Repository reduced from **`14.80 GB` → `10.63 GB`** (`4,266.46 MB` total: `6.60 MB` Group C safe-cleaned + `4,259.86 MB` Group D safely quarantined to `E:\PitchVision-Quarantine\p15_15\` with verified `restore_manifest.json`).
2. **Integrity & Protection:** All Group A assets (`.venv`, `models`, `data`, `datasets/{demo,challenge,test_videos}`, `pitchvision.db` `59/59` valid paths, `outputs/unified_p04_pnlcalib`, `backend`, `frontend/src`, `tests`, `docs`, `.git`) verified intact.
3. **Regression Suite (`pytest` with GPU video + `frontend` build/Playwright):** **59 passed, 0 failed, 0 skipped** (backend + dataset + AI analyst + PnLCalib GPU); frontend build `0` TS errors & Playwright `3 passed, 0 failed`.
4. **Full Audit Trail:** Documented in `docs/CLEANUP_REPORT.md` with exact rollback instructions.
