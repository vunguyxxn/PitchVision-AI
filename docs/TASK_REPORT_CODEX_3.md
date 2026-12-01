# TASK-P02-04 — Standalone Ball ROI and Gated Constant-Velocity Tracker

TASK ID: TASK-P02-04  
Assignee: Chat B2 / Codex — Parallel CPU Track #3  
Date: 2026-12-01 (Asia/Bangkok)  
Outcome: standalone implementation and synthetic CPU unit acceptance checks PASS. No real-video inference, detector accuracy evaluation or throughput benchmark was performed.

## Files created and scope

Exactly these five owned files were created:

- `backend/cv/ball/__init__.py`
- `backend/cv/ball/roi.py`
- `backend/cv/ball/tracker.py`
- `tests/test_ball_tracker.py`
- `docs/TASK_REPORT_CODEX_3.md`

No pipeline, calibration, team, upstream, dependencies, benchmarks or shared state/task reports were edited. The explicit file-ownership restriction overrides the general instruction to update PROJECT_STATE/CHANGELOG. No Git commit, push or remote creation. No new dependencies. Package code imports only NumPy and Python stdlib; it does not import OpenCV or any inference/model library.

## ROI interface and geometry

- `BallROI(x1, y1, x2, y2)` is a frozen dataclass with positive dimensions, integer nonnegative coordinates and exclusive x2/y2, matching NumPy half-open slices.
- `compute_ball_roi(predicted_xy, frame_wh, roi_size=640)` centers a window, then shifts it inside the frame without shrinking it at edges. Each dimension is `min(roi_size, frame_dimension)`, so tiny frames and frames with only one small dimension work correctly. Odd/fractional centers use floor for the origin. Finite predictions outside the frame produce the nearest edge window. Nonfinite centers, malformed dimensions and nonpositive sizes raise `ValueError`.
- `roi_to_full_frame(bboxes_xyxy, roi)` adds the origin to each ROI-local box, returning independent float64 `(N, 4)` coordinates without modifying the source. Empty inputs work. Nonfinite/invalid rows are preserved for the tracker to reject. Detector resize/letterbox transforms must already have been inverted into original ROI pixels before this translation.
- `crop_roi(frame, roi)` returns an independent copy, preserving pixels, dtype and color order. Manually constructed ROIs exceeding the frame raise `ValueError` rather than silently changing the coordinate origin or dimensions.

## Tracker design

The implementation uses the explicitly permitted **constant-velocity EMA** option, rather than adding a Kalman dependency or changing upstream algorithms. All six `BallTrackerConfig` defaults match the task:

| Parameter | Default |
| --- | --- |
| `max_gate_px` | 120.0 |
| `min_confidence` | 0.25 |
| `max_coast_frames` | 5 |
| `velocity_damping` | 0.90 |
| `ema_vel_alpha` | 0.6 |
| `roi_size` | 640 |

`RobustBallTracker.update(frame_id, bboxes_xyxy, confidences=None)` operates entirely in original full-frame pixel coordinates. It filters nonfinite/reversed/zero-area boxes, negative top-left coordinates and nonfinite/out-of-range/below-threshold confidence values. No frame dimensions are supplied to update, so callers remain responsible for detector clipping to actual right/bottom image bounds.

When uninitialized/lost, it selects the highest-confidence valid candidate, initializes velocity to zero, and emits `OBSERVED`. With no confidences, candidates have equal association weight and deterministic input-order tie-breaking; exported confidence is `None`, because a detector confidence was not provided.

For an active track it predicts the current position from previous position plus velocity and gates by Euclidean distance. The gate is inclusive and expands as `max_gate_px * (1 + 0.5 * preceding_missed_frames)`. Among gated candidates it selects the lowest distance; higher confidence breaks exact distance ties. A distant high-confidence false positive cannot override a nearby gated observation.

Observed position and bbox are the actual matched measurement. Velocity updates as:

```text
measured_velocity = (current_observed_position - last_observed_position)
                    / (current_frame_id - last_observed_frame_id)
velocity = alpha * measured_velocity + (1 - alpha) * previous_velocity
```

Using the last **observed** position and elapsed time avoids treating a coasted estimate as a new measurement. Initial EMA velocity has a short convergence period; positions remain measured rather than being delayed by smoothing.

No accepted match increments the missing-frame count. For up to five consecutive unobserved frames the tracker moves with its current velocity, damps velocity by 0.9, multiplies available confidence by 0.8, and emits `ESTIMATED` with `detected=False`, `bbox_xyxy=None`, `use_roi=True`. If no detector confidence was supplied, confidence remains `None` rather than inventing a score. Frame 6 emits `MISSING` with no position, bbox, velocity or confidence and `use_roi=False`. The old motion and observation references are cleared. Reacquisition after loss selects a fresh highest-confidence candidate without an old gate/velocity.

`BallTrackState` is frozen and holds independent tuple values. Predictions never become detections: only matched `OBSERVED` results set `detected=True` and include a bbox. MISSING never carries stale coordinates. ESTIMATED confidence is a decaying quality value derived from the last supplied confidence, not a calibrated detection probability.

`suggest_roi(frame_wh)` is a pure query around the **next-frame prediction**, not the last measurement. It returns `None` when lost and never advances the state. The same full-frame geometry is used for both observed and coasted states. Finite predicted centers outside the image generate an edge ROI; no position is invented or clipped into a measured detection.

Frame IDs must be nonnegative integers and increase strictly. Input shapes/order/configuration are validated before mutation. NumPy integer frame IDs are accepted. Skipped IDs count as elapsed unobserved frames: damping uses a geometric displacement sum, velocity measurements use actual elapsed frame count, and missing-frame limits count elapsed frames, not update calls. If the old track has already expired before the current frame, a supplied candidate initializes a fresh track. `suggest_roi` targets the next consecutive frame, so normal integration should call update on every frame, including frames with no detections, and reset on seeks/cuts/new streams.

## Verification

Exact requested command, from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_ball_tracker.py -q -p no:cacheprovider
```

Full final output:

```text
......................................................                   [100%]
54 passed in 0.93s
```

0 failures, 0 skipped; runtime <5 seconds. Initial test run: 52 passed in 0.83s; after adding ROI-to-tracker mapping and prediction-vs-old-position regressions: final result above. No failing test run occurred. Bytecode and pytest cache writes were disabled to avoid generated files outside the ownership list.

All tests use synthetic NumPy boxes, image arrays, scores and trajectories. They are **unit checks, not real inference PASS claims**. No model output was loaded or fabricated as real evidence, and no mock was required. Coverage includes:

- Center, all four edges/corners, outside-frame predictions, tiny frames, one-small-dimension frames, odd/fractional windows, immutable ROI, exact local/global round trip and independent image/box copies.
- Linear and accelerating curved passes, accurate measured centers, default EMA convergence and bounded curved-pass velocity lag.
- Highest-confidence initialization, optional absent confidences, confidence threshold boundary and invalid candidate filtering.
- A synthetic 300 px distant high-confidence sock candidate, distance-first/confidence-tie association, exact gate boundary, gate expansion, and choosing the moving ball over a high-confidence candidate at its old position.
- Three-frame occlusion with exact damped predictions/decaying confidence and reacquisition, five-frame coast cap, frame-6 MISSING, no stale ROI and fresh far-away reacquisition.
- Actual elapsed time across skipped IDs, damping values 0/0.9/1, large-gap expiry, next-frame ROI semantics, scene-cut reset, zero coast allowance, malformed shape/configuration and atomic frame-order validation.
- Full synthetic ROI-local detection -> full-frame translation -> tracker update, plus isolated import validation excluding model libraries and OpenCV.

Runtime inspection command:

```powershell
.\.venv\Scripts\python -B -c "import sys, platform, numpy; from backend.cv.ball import RobustBallTracker; print('Python:', platform.python_version()); print('NumPy:', numpy.__version__); print('CPU:', platform.processor()); print('Forbidden modules loaded:', sorted({'torch', 'ultralytics', 'transformers', 'cv2', 'sports.common.ball'} & set(sys.modules)))"
```

```text
Python: 3.11.3
NumPy: 1.26.4
CPU: Intel64 Family 6 Model 151 Stepping 2, GenuineIntel
Forbidden modules loaded: []
```

## Proposed UnifiedCVPipeline integration

The following is a future integration example, not a change to the parallel pipeline. Detection callbacks are supplied by the existing caller; this package does not load/run them. Detection boxes must be unresized pixels in the input image given to each callback.

```python
from backend.cv.ball import RobustBallTracker, crop_roi, roi_to_full_frame

# Once per ordered video stream:
ball_tracker = RobustBallTracker()

# Inside the future pipeline loop, after any explicit cut/seek reset:
height, width = frame_bgr.shape[:2]
roi = ball_tracker.suggest_roi((width, height))
if roi is None:
    # Existing full-frame/tiled detector, acquisition or lost-track fallback.
    boxes_full, scores = detect_ball_full_frame(frame_bgr)
else:
    crop = crop_roi(frame_bgr, roi)
    # One original-resolution ROI; invert any detector letterbox/resize first.
    boxes_local, scores = detect_ball_single_image(crop)
    boxes_full = roi_to_full_frame(boxes_local, roi)

ball = ball_tracker.update(frame_id, boxes_full, scores)
# Export ball.detected, ball.source, ball.pixel_position, ball.bbox_xyxy,
# ball.confidence, ball.missed_frames and ball.use_roi as appropriate.
# ESTIMATED must remain detected=False and must not inflate detection coverage.
# MISSING has pixel_position=None; next suggest_roi returns None for full scan.

# Explicit scene cut, seek or new video, BEFORE suggesting the next ROI:
ball_tracker.reset()
```

Integration must preserve `OBSERVED` / `ESTIMATED` / `MISSING` and null bbox/coordinates rather than converting coasted positions into detections. Pixel-to-pitch calibration is a separate caller responsibility, with its own validity and source handling.

This distance gate rejects inconsistent motion; it cannot semantically distinguish a sock from a ball inside the gate, nor guarantee correct initial acquisition. Rapid acceleration/camera motion can reject a true ball and intentionally lead to full-frame fallback after the bounded coast. Actual gate tuning, ROI detection recall and speed gains need separately authorized real-video integration/benchmarking. A 640 ROI is only a scheduling/geometry helper here; no detector latency or reduction in inference time was measured.
