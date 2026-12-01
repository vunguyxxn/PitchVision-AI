# TASK-P02-02 — Standalone Robust Pitch Calibration & Homography Engine

TASK ID: TASK-P02-02  
Assignee: Chat B2 / Codex, Parallel CPU Track  
Date: 2026-12-01 (Asia/Bangkok)  
Outcome: standalone implementation and synthetic CPU unit acceptance checks PASS. Real-video inference and benchmark improvements have **not** been evaluated in this task.

## Files created

Only these seven owned files were created:

- `backend/cv/calibration/__init__.py`
- `backend/cv/calibration/validator.py`
- `backend/cv/calibration/homography.py`
- `backend/cv/calibration/temporal.py`
- `backend/cv/calibration/engine.py`
- `tests/test_calibration.py`
- `docs/TASK_REPORT_CODEX.md`

No pipeline/adapters, upstream source, dependencies, benchmarks, shared state/changelog, or other task reports were edited. The explicit parallel ownership restriction takes precedence over the general requirement to update PROJECT_STATE/CHANGELOG. No commit, remote creation, or push was performed. No models, videos, inference or GPU operations were used.

## Design and mathematical choices

- `CalibrationConfig` provides all specified defaults and rejects invalid numeric settings. Public arrays use `(N, 2)` correspondence shapes; confidence is optional `(N,)`. Shape mismatches raise `ValueError`. Empty `(0, 2)` arrays or empty lists represent no observations; pitch vertices must have the same shape as keypoints (normally retain the full 32 vertices and pass zero keypoints during detector dropouts).
- `estimate_homography_ransac` excludes nonfinite image/pitch coordinates, image coordinates with x or y <= 1, and nonfinite/out-of-range/low confidence. It guards minimum count and spatial spread before calling the solver. Structured `HomographyEstimate` retains filtered correspondences and the RANSAC inlier mask for validation.
- RANSAC is **pitch cm -> image pixels**, using `cv2.findHomography(dst_cm, src_px, method=cv2.RANSAC, ransacReprojThreshold=...)`. Destination residuals therefore use actual image pixels, not centimeters. Safe inversion produces float64 `H_img_to_pitch`. Singular fits and OpenCV solver errors produce a missing result.
- Spatial spread uses the ratio of smaller/larger singular values of centered point coordinates, checked for both image and pitch sets, including the inlier-only sets. This rejects strictly and nearly collinear configurations.
- Geometry checks finite values, rank 3, safe inverse, minimum inliers, positive local Jacobian determinant, no denominator sign reversal/vanishing across the keypoint domain and reference pitch corners, and median **inlier** image reprojection error <= the configured limit. Orientation uses `det(H) / w^3`, which is invariant to the arbitrary scale/sign of H; orientation assumes pitch x/y and image x/y have matching handedness. Mirrored cameras are deliberately rejected. Validation conservatively rejects a horizon crossing the configured whole reference pitch.
- Temporal filtering projects five fixed pitch anchors through the previous/current inverse homographies, then blends their image positions with alpha weighting the new observation. A median displacement exceeding `max_temporal_jump_cm` in the previous pitch coordinate system clears history and accepts the fresh observation without blending. The engine revalidates each blend against the current observed inliers; an invalid blend falls back to the independently validated **current** observation, never an old homography. Returned reprojection error describes the matrix actually returned.
- LK uses grayscale images at <=640x360, Shi-Tomasi corners, pyramidal forward/backward consistency (<1.5 LK pixels), photometric track error, in-bounds tracks and RANSAC motion fit (2 LK pixels). It requires >=`min_flow_inliers` and >=60% motion inliers. Broad warped-image photometric agreement and >=50% overlap prevent a small surviving overlay from justifying an unrelated scene. These are conservative CPU heuristics, not a semantic shot-boundary detector.
- Flow propagation is `H_current_gray_to_pitch = H_previous_gray_to_pitch @ inv(H_previous_to_current)`, with explicit resize coordinate conversion back to original full-resolution image pixels. The propagated geometry and camera jump are checked again. Flow errors measured on resized frames are internal checks; they are not reported as observed pitch-keypoint reprojection metrics.
- Recovery is allowed only for insufficient-keypoint dropouts with a consecutive available frame history. It produces `RECOVERED_FLOW` / `ESTIMATED` for at most five successive frames. Confidence starts with observed inlier fraction times `exp(-median_error/max_error)` and multiplies by 0.8 for every recovered frame. Confidence is a bounded quality heuristic, not a calibrated probability. Recovery frame 6 produces `RECOVERY_EXHAUSTED` / `MISSING`. Any flow failure, incompatible frame scale, missing image, or invalid observed geometry clears history immediately. A later frame cannot resurrect the last observed transform without a new valid observation.
- Flow results deliberately report `num_inliers=0` and `reproj_err_px_median=None`: there are no observed pitch-keypoint inliers during the gap. `num_keypoints` always counts the current filtered detector correspondences.
- `project_points_m` explicitly divides homogeneous coordinates, checks finite outputs and the configured pitch bounds plus margin, and converts cm to meters. Missing calibration yields `None`/`MISSING`; invalid or horizon/out-of-bounds points yield `None`/`INVALID`; usable points retain `OBSERVED` or `ESTIMATED`. Reference pitch dimensions are explicitly described as assumptions in every result.

## Verification

All tests use synthetic projective camera coordinates, synthetic textured images and NumPy/OpenCV CPU operations. They are **not real inference PASS claims**. The LK recovery tests execute actual `goodFeaturesToTrack`, forward/backward `calcOpticalFlowPyrLK` and RANSAC on image sequences at 640x360 and 1920x1080. Mocked tests are limited to explicitly labeled failure/argument injection: RANSAC solver failure, RANSAC call capture, and LK forward/backward inconsistency.

Coverage includes 32-landmark clean recovery (<0.5 px and <0.05 m player error), two +250 px outliers among ten landmarks (8 inliers, <2 px and <0.2 m player error), raw DLT error >1 m, pixel-space call direction/threshold and 3-4-5 pixel residual units, confidence/coordinate filtering, collinear/near-collinear guards, counts 0-3, real LK pan recovery (+15/+5 px per frame), decaying confidence and strict cap, missing-frame/scene-change/shape failure, fresh observation after exhaustion, hard camera jump, consistent smoothing and reprojection fallback, singular/nonfinite/mirrored/horizon/error/insufficient-inlier rejection, explicit reset, per-point invalidity including horizon division, zero recovery cap and malformed inputs/configuration.

Bytecode writes were disabled for the session to avoid generated files outside the ownership list:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python -m pytest tests/test_calibration.py -q -p no:cacheprovider
```

Full final pytest output:

```text
.....................................                                    [100%]
37 passed in 0.93s
```

0 failed, 0 skipped. Runtime is below 10 seconds. Initial implementation run: 33 passed in 0.87s; after added failure/horizon/cap checks and broad photometric gating, the final result above passed. No test failure occurred in these runs.

Runtime inspection command:

```powershell
.\.venv\Scripts\python -c "import sys, platform, cv2, numpy; from backend.cv.calibration import CalibrationEngine; print('Python', platform.python_version()); print('NumPy', numpy.__version__); print('OpenCV', cv2.__version__); print('Processor', platform.processor()); print('torch imported:', 'torch' in sys.modules); print('ultralytics imported:', 'ultralytics' in sys.modules); print('Device: CPU; NumPy and OpenCV ndarray operations only')"
```

```text
Python 3.11.3
NumPy 1.26.4
OpenCV 4.11.0
Processor Intel64 Family 6 Model 151 Stepping 2, GenuineIntel
torch imported: False
ultralytics imported: False
Device: CPU; NumPy and OpenCV ndarray operations only
```

No dependency changes; existing environment versions were reused. No claim is made about real-video speed, calibration coverage, player jumps or inference accuracy. These require TASK-P02-03 integration and separately authorized benchmarking.

## Integration interface for TASK-P02-03

Create one engine per ordered video stream, call once per consecutive frame, and reset on explicit scene cuts, seeks, or source changes. The future `UnifiedCVPipeline` per-frame loop can use:

```python
import numpy as np
from backend.cv.calibration import CalibrationConfig, CalibrationEngine

# Once per stream, before the frame loop:
calibration = CalibrationEngine(CalibrationConfig())
pitch_vertices_cm = np.asarray(pitch_config.vertices, dtype=np.float64)

# Inside the future pipeline frame loop, after pitch detection:
result = calibration.update(
    keypoints_xy=keypoints_xy,          # (32, 2), zeros for unavailable points
    pitch_vertices_cm=pitch_vertices_cm,
    confidences=keypoint_confidences,   # (32,), or None
    frame_bgr=frame_bgr,               # consecutive uint8 BGR frames enable LK
)
pitch_positions_m, position_sources = calibration.project_points_m(
    player_bottom_center_pixels, result
)
# Preserve result.status/source/confidence and per-point None/status on export.
# On an explicit cut/seek/new stream:
calibration.reset()
```

This is an integration proposal, not a modification to the parallel pipeline. The currently inspected `PipelineStages.calibrate` callback only accepts keypoints and the current `CalibrationRecord` schema only permits `valid=True` with `status='OK'`. TASK-P02-03 must explicitly wire consecutive frames/confidences and extend/map the schema to preserve `RECOVERED_FLOW`, calibration source and confidence, and per-point sources. Passing recovered results into the existing schema unchanged would be incompatible; never relabel flow as `OBSERVED` or silently treat it as ordinary observed `OK`.
