# Task Report — TASK-P02-06 (Parallel CPU Track — Antigravity Chat B1)

**TASK ID:** `TASK-P02-06`  
**ASSIGNEE:** Antigravity Chat B1 (100% CPU-Only Parallel Track)  
**DATE:** 2026-12-01 (Asia/Bangkok)  
**STATUS:** **PASS**

---

## 1. Parallel Coordination & Scope Verification

- **100% CPU-ONLY:** Zero PyTorch CUDA, YOLO, SigLIP, or GPU inference calls anywhere in code or tests. Dependencies used: `numpy`, `cv2`, `supervision` (CPU), Python stdlib only. Zero new third-party dependencies added.
- **Exclusive file ownership (ONLY these 6 files created):**
  1. `backend/cv/tracking/__init__.py`
  2. `backend/cv/tracking/scene_cut.py`
  3. `backend/cv/tracking/cmc.py`
  4. `backend/cv/tracking/tracker.py`
  5. `tests/test_tracking_cmc.py`
  6. `docs/TASK_REPORT_B1_CMC.md`
- **Zero overlap:** No files under `backend/cv/pipeline/*`, `backend/cv/calibration/*`, `backend/cv/team/*`, `backend/cv/ball/*`, `docs/PROJECT_STATE.md`, `docs/TASK_REPORT.md`, `benchmarks/*`, or `E:/PitchVision-References/sports` were touched. No Git commit or push performed.

---

## 2. Design Summary

### `backend/cv/tracking/scene_cut.py` — `SceneCutDetector`
- Downscales consecutive frames to `320×180` (`INTER_AREA`), computes 32×32 HSV hue-saturation histogram Bhattacharyya distance (`hist_diff`) and grayscale Mean Absolute Difference (`gray_mad`).
- Default thresholds: `hist_diff_threshold=0.35`, `gray_mad_threshold=30.0`, `require_both=True` (configurable) to stay `False` during smooth broadcast pans/zooms while reliably firing `True` on hard cuts/replays.
- Returns `SceneCutResult(is_cut, hist_diff, gray_mad)` and exposes `reset()`.

### `backend/cv/tracking/cmc.py` — `SparseOpticalFlowCMC` & `warp_boxes_xyxy`
- Downscales grayscale frames to width `<= 640` (preserving aspect ratio, e.g., `640×360` for 1080p) and masks out dilated player bounding boxes on **both** previous frame (before `cv2.goodFeaturesToTrack`) and current frame (after optical flow) so foreground player motion cannot corrupt background camera warp.
- Tracks Shi-Tomasi corners with forward-backward `cv2.calcOpticalFlowPyrLK` (`fb_max_error=1.5 px`), estimates 2×3 partial affine via `cv2.estimateAffinePartial2D(..., method=cv2.RANSAC)`, validates inlier count (`min_inliers=8`) and scale sanity (`0.7 <= scale <= 1.4`), and rescales the affine matrix back to full-frame pixel coordinates.
- Safe fallback returns `CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE, ...)` on blank/low-texture frames without raising.
- `warp_boxes_xyxy(boxes_xyxy, affine_2x3)` transforms all 4 corners of each box and computes the axis-aligned warped `[x1, y1, x2, y2]` bounds.

### `backend/cv/tracking/tracker.py` — `CMCAwarePlayerTracker`
- Wraps `sv.ByteTrack(minimum_consecutive_frames=3)` with a short-term lost-track buffer (`max_stitch_frames=10`).
- On each frame, estimates inter-frame camera motion via `SparseOpticalFlowCMC` and warps lost-track boxes (including tracks dropped on the current frame, preventing 1-frame warp lag and enabling both 0-frame rapid-pan switch recovery and multi-frame occlusion recovery).
- Performs **1-to-1 greedy IoU stitching** (`stitch_iou_threshold=0.35`) of brand-new ByteTrack IDs against CMC-warped lost tracks with strict invariants:
  - **Class isolation:** never merges different `class_id`s (player vs goalkeeper vs referee).
  - **1-to-1 uniqueness:** two detections in the same frame can never receive the same canonical `track_id`.
  - **Scene-cut isolation:** `reset()` clears ByteTrack, CMC, active/lost buffers, and raw→canonical map while keeping canonical IDs monotonically non-colliding.
- Exposes `update(frame_id, detections, frame_bgr=None) -> sv.Detections`, `get_stats() -> dict`, and `reset()`.

---

## 3. Exact CPU Test Command & Output

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python -m pytest tests/test_tracking_cmc.py -q -p no:cacheprovider
```

```text
.......                                                                  [100%]
7 passed in 2.75s
```

**Verified test cases (`tests/test_tracking_cmc.py`):**
1. `test_scene_cut_smooth_pan_vs_hard_cut` — smooth 5-frame pan stays `False`; hard cut triggers `True`; `reset()` clears state.
2. `test_sparse_optical_flow_cmc_recovers_translation_with_foreground_mask` — recovers `(dx=+25 px, dy=+8 px)` within `< 1.5 px` despite a large opposite-moving foreground distractor masked out, and verifies `warp_boxes_xyxy`.
3. `test_sparse_optical_flow_cmc_safe_fallback_on_blank_frames` — blank frames return `valid=False` + `IDENTITY_AFFINE` without crash.
4. `test_cmc_tracker_stitches_rapid_pan_track_drop` — real `sv.ByteTrack` + real `SparseOpticalFlowCMC` under `+28 px/frame` pan and 2-frame occlusion; stitches ByteTrack's newly spawned ID back to the original canonical `track_id` (`stitched_merges >= 1`, `canonical_ids < raw_bytetrack_ids`).
5. `test_cmc_tracker_enforces_one_to_one_uniqueness` — overlapping adjacent players never collide onto duplicate canonical IDs.
6. `test_cmc_tracker_enforces_class_isolation` — lost player (`class_id=2`) is never stitched to referee (`class_id=3`) at identical bbox.
7. `test_cmc_tracker_reset_prevents_cross_cut_stitching` — `reset()` on scene cut prevents cross-cut stitching (`stitched_merges == 0`).

---

## 4. Clean Integration Snippet for `UnifiedCVPipeline`

```python
from backend.cv.tracking import CMCAwarePlayerTracker, SceneCutDetector

scene_cut = SceneCutDetector()
cmc_tracker = CMCAwarePlayerTracker(minimum_consecutive_frames=3, max_stitch_frames=10)

# Inside the frame loop of UnifiedCVPipeline.run():
cut = scene_cut.update(frame)
if cut.is_cut:
    cmc_tracker.reset()
    # Also call calibrator.reset(), team_voter.reset(), ball_tracker.reset()

tracked = cmc_tracker.update(frame_id=frame_id, detections=raw_det[non_ball_mask], frame_bgr=frame)
# At end of run, persist cmc_tracker.get_stats() into run_summary.json
```
