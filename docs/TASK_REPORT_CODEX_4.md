# TASK-P02-08 — Compact CPU Data Engine

Date: 2026-12-01 (Asia/Bangkok). Implementation and synthetic CPU unit tests completed.

Created exactly five owned repository files:

- `backend/data_engine/__init__.py`
- `backend/data_engine/loader.py`
- `backend/data_engine/trajectory.py`
- `tests/test_data_engine.py`
- `docs/TASK_REPORT_CODEX_4.md`

No edits to CV, shared docs, benchmarks, dependencies or upstream. No GPU, PyTorch, OpenCV or model imports; no commit/push. Shared PROJECT_STATE/CHANGELOG were deliberately left untouched under this task's explicit ownership restriction.

Loader streams JSONL, groups non-null track IDs, preserves original coordinates/evidence/confidence, sorts existing samples and rejects duplicates, nonmonotonic timestamps, inconsistent track roles, malformed source/coordinate pairs and invalid-calibration leaks. Player, goalkeeper and referee tracks are supported; ball/untracked records are ignored. Missing timestamps use frame_id/fps only when fps is explicitly supplied; supplied timestamps are never replaced. Missing frames are never inserted.

Cleaner gates **raw** consecutive displacement at 12.5 m/s before causal EMA (default alpha 0.5). A rejected point keeps its original fields but has null cleaned coordinates/speed, is_outlier=True and clean_source=INVALID. Missing/invalid/outlier rows and gaps >0.20 s break segments. The next usable point starts anew. Analytics respects those boundaries even if given a larger max_gap_s later; it never reconnects a cleaner-rejected interval.

Kinematics sums only adjacent accepted cleaned intervals. Distance/mean/max speed are null without any usable interval, while a genuinely stationary interval returns zero. Duration is summed accepted interval coverage, **including ESTIMATED evidence**, not elapsed video span. Extra invalid/estimated sample counts distinguish evidence. Smoothed distances can be attenuated: the 5 m/s, 2 s synthetic run gives exactly 10 m/5 m/s with alpha=1; default EMA gives approximately 9.8 m/4.9 m/s. These are measured unit-test expectations, not real player metrics. Pitch units/geometry remain pipeline reference assumptions.

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_data_engine.py -q -p no:cacheprovider
```

Final output:

```text
.............................                                            [100%]
29 passed in 0.80s
```

0 failures, 0 skipped; <2 s. Tests cover loader statuses/roles/order/timestamps/invariants, exact runner and EMA behavior, 200 m/s teleport rejection, short explicit and long unrecorded gaps, looser analytics gap thresholds, boundary speeds/times, empty/single/isolated samples, stationary zero, bad configs/order and a fresh-process import check excluding CV/model libraries. All data is synthetic; no real inference claim. Initial run: 29 passed in 0.92s. While adding boundary regression assertions, two test expectations incorrectly used 0.4 m instead of the smoothed 0.2 m; corrected those expectations, then obtained the final passing result above.

Minimal interface:

```python
from pathlib import Path
from backend.data_engine import load_tracks_from_jsonl, clean_track_trajectory, compute_track_kinematics

tracks = load_tracks_from_jsonl(Path("frames.jsonl"))
for track_id, series in tracks.items():
    cleaned = clean_track_trajectory(series)
    metrics = compute_track_kinematics(cleaned)
```
