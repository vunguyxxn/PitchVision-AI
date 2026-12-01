# TASK-P02-09 — Compact CPU Player and Team Analytics

Date: 2026-12-01 (Asia/Bangkok). Standalone implementation and synthetic CPU unit checks completed.

Created exactly five owned repository files:

- `backend/analytics/__init__.py`
- `backend/analytics/player.py`
- `backend/analytics/team.py`
- `tests/test_analytics.py`
- `docs/TASK_REPORT_CODEX_5.md`

No other repository files edited, no new dependencies, no GPU/CV/SciPy/model imports and no commit/push. Shared state/changelog and the parallel CV track were left untouched under the task's explicit ownership restriction.

Player analytics reuses `backend.data_engine.compute_track_kinematics`. Heatmaps count finite usable non-outlier OBSERVED/ESTIMATED samples, clamp bin coordinates to the assumed 120x70 m reference pitch, return rows=y/columns=x (8x12 by default), and normalize occupancy to 1.0. No usable points returns None. Heatmaps are sample-weighted, not time-weighted; averages use original usable cleaned positions without bin clamping.

Sprints accumulate consecutive qualifying intervals with speed >=7 m/s for >=0.5 s. A sample's speed describes the interval ending there. Missing/invalid/outlier samples, long gaps, speed below threshold and cleaner segment boundaries terminate bouts. Cleaner boundaries remain respected even when analytics is called with a larger max_gap_s. Sprint distance sums actual cleaned displacement only in qualifying bouts. Insufficient intervals yield null distance/speed metrics; a track with valid intervals but no qualifying sprint has sprint_distance_m=0. Every result states the observed-track-window scope, includes usable ESTIMATED evidence, and makes no full-match or real-player-identity inference.

Team geometry excludes nonfinite rows and defaults to at least four visible outfield players. Below threshold every geometry field is None. Width is y extent, length is x extent, compactness is mean Euclidean distance to centroid. A sorted monotone-chain hull plus translated shoelace formula computes area without SciPy/OpenCV; collinear/coincident points have area 0. Duplicate positions count as input players but are deduplicated for the hull. Callers supply positions for one team's outfield players in consistent meters; no unseen players are inferred.

Aggregation gives equal weight to valid frames and returns `mean_<metric>` / `median_<metric>` for width, length, compactness and hull area. No valid frames gives null geometry; no input frames also gives a null valid-frame percentage (undefined denominator). The visibility note explicitly limits conclusions to in-frame players, not formations.

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_analytics.py -q -p no:cacheprovider
```

Final output:

```text
...........................                                              [100%]
27 passed in 0.79s
```

0 failures, 0 skipped; <2 s. All tests use synthetic data, with no real inference/analytics accuracy claim. Coverage includes the 8 m/s, 1 s runner (one sprint, 8 m, mean position [24,30]), short bouts, exact thresholds, separated bouts/gaps, cleaner boundaries, empty/invalid/outlier tracks, estimated evidence, heatmap orientation/clamping/normalization, the exact 600 m² rectangle, partial visibility, duplicate/interior/translated/collinear hulls, mixed-frame aggregates and isolated import restrictions. Initial run had one boundary failure (26 passed): floating-point subtraction made some mathematically 7 m/s intervals slightly lower than 7. Inclusive comparisons now tolerate 1e-12 rounding; the final full task suite passes above.

Minimal interface:

```python
from backend.analytics import compute_player_analytics, compute_frame_team_shape, aggregate_team_shapes

player_metrics = compute_player_analytics(cleaned_samples)
shape = compute_frame_team_shape(visible_team_outfield_positions_m)
team_metrics = aggregate_team_shapes([shape])
```
