# Technical decisions (ADR log)

## ADR-001: Keep vs Improve vs Replace after Phase 01 Baseline (2026-12-01)

Based on real inference across 6 Main Broadcast Camera clips (4,500 frames, `benchmarks/baseline_telemetry.json` and `outputs/baseline_reviews/`):

| Module | Decision | Evidence & rationale |
|---|---|---|
| Player/GK/Ref detector (`football-player-detection.pt` @ 1280) | **KEEP** | 100% frame coverage, strong recall, zero spectator FPs, 4.72 FPS on RTX 3050. Drop its noisy `ball` class predictions in downstream fusion. |
| Pitch keypoint detector (`football-pitch-detection.pt`) | **KEEP (base)** | 11.05 FPS, 8.3–10.0 keypoints/frame. Sufficient signal to upgrade homography/calibration first before evaluating heavier external models (PnLCalib/BroadTrack). |
| Camera Calibration & Homography (`ViewTransformer`) | **REPLACE / UPGRADE FIRST (Priority #1)** | Upstream crashes on `<4` keypoints (5/6 clips fail 3–51 frames), lacks RANSAC/confidence filtering/validation/smoothing, causing 11.7–15.8 px median reprojection error and 2.7–19.6% physically impossible `>2 m/frame` jumps. |
| Team Classification (`TeamClassifier`) | **IMPROVE** | Per-frame SigLIP+UMAP+KMeans on full bbox crops causes 1.5–6.4% track flips and whole-frame collapse (`SNGS-060` f150). Add torso-only cropping + per-track temporal voting + Unknown confidence threshold. |
| Player Tracking (`ByteTrack`) | **IMPROVE** | 54–107 tracks per 30 s clip (median 22–38 f on 5/6 clips) under camera pan. Add camera-motion compensation / tracker tuning (or BoT-SORT) and benchmark before/after. |
| Ball Detection (`InferenceSlicer` 640×640 + `BallTracker`) | **IMPROVE** | 1.22 FPS bottleneck and drops to 25.3% coverage under shadow (`SNGS-040`). Needs faster ROI/stride strategy + motion validation + explicit OBSERVED/MISSING state. |
| Upstream `E:/PitchVision-References/sports` | **KEEP UNMODIFIED** | Pin at `e93359011b2b968a5ef0465613bf6a34f098c885`; build PitchVision's improved modules cleanly under `backend/cv/` rather than patching upstream. |

---

## ADR-002: Integrate `mguti97/PnLCalib` as Pluggable `--calibrator pnlcalib` (2026-12-01, `TASK-P04-02`)

- **Problem:** Ground-truth evaluation (`TASK-P03-01`, `TASK-P04-01`) proved that 32-keypoint `YOLOv8x-pose` hits a `5.15–19.03 m` MAE floor on Main Broadcast Camera and suffers prolonged left↔right penalty-box symmetry flips (`P90 = 55–61 m` on `SNGS-078`/`SNGS-187`).
- **Decision:** Integrate `mguti97/PnLCalib` (pinned commit `42088864170f75ea02e76d20e9a9a1db59edb3e3`, isolated outside Git at `E:/PitchVision-References/PnLCalib`) via a thin pluggable adapter (`backend/cv/calibration/pnlcalib_adapter.py`) selected with `--calibrator pnlcalib` (retaining `--calibrator yolo` and `--engine baseline`).
- **Evidence (5-clip SoccerNet SN-GSR-2024 Ground Truth, 3,750 frames):**
  - Pitch 105×68 MAE collapsed **8×–27×** to **`0.645–0.946 m`** across all 5 clips (Cleaned: **`0.552–0.832 m`**).
  - P90 error collapsed to **`1.22–1.77 m`** (down from `7.62–60.85 m`); `out_of_pitch` dropped to **`0.02%–0.63%`**; Ball Pitch MAE improved >10× to **`0.72–1.19 m`** on demos.
  - Peak Torch VRAM **`1,866 MB`** on RTX 3050 6 GB (`--half`); dense `calib_stride=1` runs at `0.69–1.54 FPS` (with optional `--calib-stride 2` LK bridging verified within `6 mm` MAE on 50f `SNGS-060`).
- **License Trade-off:** `PnLCalib` source code is **GPL-2.0-or-later** (weights `SV_kp`, `SV_lines` are **CC BY 4.0**). Kept isolated outside project Git for private local evaluation; copyleft obligations must be resolved before any distribution or commercial release.
