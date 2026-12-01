# ACTIVE TASK (ANTIGRAVITY CHAT B1 — PARALLEL CPU TRACK) — PitchVision AI

**TASK ID:** TASK-P02-06  
**ASSIGNEE:** Antigravity Chat B1 (Parallel CPU Track)  
**PHASE:** Phase 02/03 Preparation (Bottleneck #2 — Camera Motion Compensation & Scene-Cut Reset)  
**PRIORITY:** High  
**TITLE:** Build Standalone CPU Camera-Motion-Compensated Tracking & Scene-Cut Detector (`backend/cv/tracking/`) — CPU-Only, Zero File Overlap with Codex  
**STATUS:** TODO

---

## PARALLEL COORDINATION RULES (STRICT — READ FIRST!)

Codex (Chat B2) is currently executing the primary task **`TASK-P02-05`** (`backend/cv/pipeline/*`, `tests/test_unified_pipeline.py`, `docs/TASK_REPORT.md`, `docs/PROJECT_STATE.md`, `docs/BASELINE_REPORT.md`, `docs/CHANGELOG.md`, `benchmarks/*`) and has **exclusive access to the NVIDIA RTX 3050 GPU**.

To guarantee ZERO merge conflicts and ZERO GPU contention:
1. **100% CPU-ONLY:** Do **NOT** run PyTorch CUDA, YOLO, SigLIP, or any GPU inference. NumPy + OpenCV + `supervision` (CPU) + Python stdlib only.
2. **EXCLUSIVE FILE OWNERSHIP (ONLY create/edit these files):**
   - `backend/cv/tracking/__init__.py`
   - `backend/cv/tracking/scene_cut.py`
   - `backend/cv/tracking/cmc.py`
   - `backend/cv/tracking/tracker.py`
   - `tests/test_tracking_cmc.py`
   - `docs/TASK_REPORT_B1_CMC.md`
3. **DO NOT TOUCH ANY OTHER FILE** (`backend/cv/pipeline/*`, `backend/cv/calibration/*`, `backend/cv/team/*`, `backend/cv/ball/*`, `docs/ACTIVE_TASK.md`, `docs/TASK_REPORT.md`, `docs/PROJECT_STATE.md`, `docs/BASELINE_REPORT.md`, `docs/CHANGELOG.md`, `benchmarks/*`, `pyproject.toml`, `E:/PitchVision-References/sports`). Do NOT commit or push.

---

## CONTEXT

Phase 01 6-clip telemetry (`benchmarks/baseline_telemetry.json`) proved **Tracking Fragmentation is Bottleneck #2**:
- Upstream `sv.ByteTrack(minimum_consecutive_frames=3)` has **no Camera Motion Compensation (CMC)**.
- Under Main Broadcast Camera pan/tilt/zoom, it spawns **54–107 unique player tracks in just 30 seconds** (median track duration only **0.88–1.52 seconds** on 5/6 clips!).
- Additionally, long real-world broadcast videos contain hard camera cuts/replays where Calibration, Tracking, Team Voter, and Ball Tracker MUST all receive an explicit `reset()` signal.

## OBJECTIVE

Build a clean, fast, CPU-only `backend/cv/tracking/` package that plugs directly into `UnifiedCVPipeline`:
1. **`scene_cut.py` — `SceneCutDetector`:**
   - Lightweight HSV histogram correlation + grayscale MAD diff between consecutive downscaled frames (e.g., 320×180), using calibrated thresholds (default `hist_diff_threshold=0.35`, `gray_mad_threshold=30.0`, requiring either or configurable mode) returning `SceneCutResult(is_cut: bool, hist_diff: float, gray_mad: float)`.
   - Must stay `False` on smooth broadcast pans/zooms and trigger `True` on hard cuts/replays.
2. **`cmc.py` — `SparseOpticalFlowCMC`:**
   - Estimates inter-frame 2D affine camera motion (`2×3` matrix `prev -> curr`) on downscaled grayscale frames (≤640×360) using Shi-Tomasi corners (`cv2.goodFeaturesToTrack`, optionally masking out player bounding boxes so foreground player motion doesn't corrupt background camera warp!) + forward-backward `cv2.calcOpticalFlowPyrLK` + `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC)`.
   - Scales affine matrix back to full-frame pixel coordinates.
   - Provides `warp_boxes_xyxy(boxes_xyxy: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray` to project previous-frame player boxes into current-frame coordinates.
   - Safe fallback: returns identity `[[1,0,0],[0,1,0]]` and `valid=False` if too few corners/inliers (never crashes).
3. **`tracker.py` — `CMCAwarePlayerTracker`:**
   - Wraps `sv.ByteTrack` with **CMC-assisted track continuity**:
     - Maintains a short-term lost-track buffer (`max_stitch_frames=10`, storing each recently lost track's last full-frame `bbox_xyxy`, `class_id`, and `last_frame_id`).
     - On each frame, estimates inter-frame camera motion `affine_2x3` via `SparseOpticalFlowCMC` (masking out current detections) and warps every lost track's buffered box forward into the current frame!
     - Runs `sv.ByteTrack` on current detections; when ByteTrack assigns a **brand-new** `tracker_id` to a detection that strongly overlaps (`IoU >= stitch_iou_threshold`, e.g., `0.35`, same `class_id`) with a **CMC-warped recently lost track**, remaps the new ByteTrack ID back to the canonical parent `track_id` (1-to-1 greedy/Hungarian matching so two players can NEVER receive the same ID!).
     - Exposes `update(frame_id: int, detections: sv.Detections, frame_bgr: np.ndarray | None = None) -> sv.Detections` (with canonical `tracker_id`s), `get_stats() -> dict` (`raw_bytetrack_ids`, `canonical_ids`, `stitched_merges`, `cmc_valid_frames`), and `reset()` for scene cuts!
   - **Data Integrity Rule:** Never merge different classes (player vs referee vs goalkeeper), never assign duplicate canonical IDs within the same frame, and never stitch across a scene cut.
4. **`tests/test_tracking_cmc.py`:** Comprehensive CPU unit tests (`< 5 s`, 0 GPU):
   - `SceneCutDetector`: smooth pan stays `False`; sudden scene change triggers `True`.
   - `SparseOpticalFlowCMC`: synthetic textured pitch panned by `(dx=+25 px, dy=+8 px)` recovers affine translation within `< 1.5 px` even with moving foreground rectangles masked out!
   - `CMCAwarePlayerTracker`:
     - Simulate a rapid camera pan where ByteTrack drops a track for 2 frames and spawns a new ID → verify `CMCAwarePlayerTracker` stitches it back to the original canonical `track_id` (`stitched_merges >= 1`, fewer unique canonical IDs than raw ByteTrack IDs!).
     - Verify 1-to-1 uniqueness (two adjacent players NEVER collide onto the same canonical ID).
     - Verify class isolation (referee never stitched to player).
     - Verify `reset()` clears all history and prevents stitching across scene cuts.

## ACCEPTANCE CRITERIA

1. Only the 6 owned files created; zero GPU/CUDA/model imports; zero new dependencies.
2. `$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_tracking_cmc.py -q -p no:cacheprovider` passes 100% on CPU (`< 5 s`, 0 failures, 0 skipped).
3. `docs/TASK_REPORT_B1_CMC.md` written with files created, design summary, exact CPU `pytest` output, and clean integration snippet for `UnifiedCVPipeline`.
