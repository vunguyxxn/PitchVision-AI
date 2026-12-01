# TASK-P04-08 — Role Flicker and Physical Transfer Gates

Date: 2026-12-01 (Asia/Bangkok). Implementation, seven CPU suites and direct raw SNGS-060 verification completed.

## Files and scope

Modified the five requested implementation/test files and created this report:

- `backend/data_engine/loader.py`
- `backend/analytics/events.py`
- `backend/visualization/report_builder.py`
- `tests/test_data_engine.py`
- `tests/test_tactical_events.py`
- `docs/TASK_REPORT_CODEX_11.md`

One additional file was modified **with explicit user approval in this chat**: `tests/test_visualization_report.py`. Its legacy fixture expected a PASS of 15.24 m in 0.24 s (63.5 m/s), incompatible with the newly required 40 m/s ceiling. Only the event/network assertions were changed to require rejection; the remaining end-to-end assertions were retained. No production exception was added for the fixture. A valid 10 m / 1 s PASS remains separately tested.

No edits to CV, configs, shared state/task reports, benchmarks, pyproject, source PnLCalib output or demo artifacts. No new dependencies, GPU/model operations, inference, commit or push. New logic uses stdlib and existing CPU interfaces. The requested seven-suite test command includes existing OpenCV CPU video tests; no model imports are needed.

## Implementation

`load_tracks_from_jsonl(..., resolve_role_flicker=False)` retains strict default behavior: role-inconsistent tracks still raise `ValueError`. With True, the loader counts original roles over existing track samples, chooses majority with deterministic priority **player > goalkeeper > referee** for ties, and uses frozen-dataclass replacement to normalize sample roles. It preserves source track IDs, frame/time ordering, coordinates, evidence sources, team IDs and confidence. No frame insertion, splitting or identity merging occurs. Original counts remain available as additive `TrackSeries.role_counts` metadata. Duplicate-frame, timestamp and coordinate/calibration invariants remain enforced.

`build_match_report` opts into this normalization, includes `summary_meta.role_flicker_tracks_count` and per-track resolution/counts, and records the count/method/caveat in `honesty_notes`. Reported player entries also retain original role counts. Majority normalization is an offline heuristic, not proof of a true role or physical identity, and may change which samples contribute to outfield/keeper metrics.

`detect_ball_events` adds defaults `max_ball_speed_mps=40.0`, `min_pass_distance_m=1.5`. Finite endpoint displacement divided by release-to-reception time must be <=40 m/s for both PASS and TURNOVER. Same-team PASS also needs >=1.5 m; close TURNOVER remains allowed. Thresholds are configurable and validated finite, with speed >0 and distance >=0. A 1e-12 tolerance handles boundary roundoff. Rejected transfers still advance stable-spell history, preventing a later event from skipping the rejected owner. Existing UNKNOWN/unrecorded-frame barriers, hold and transfer-gap rules remain intact.

These are candidate-quality gates, not full trajectory/touch validation. The report includes the gate limits and that caveat; it does not present the threshold as a universal measured maximum for real football.

## Tests

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_data_engine.py tests/test_analytics.py tests/test_tactical_events.py tests/test_visualization_report.py tests/test_ai_analyst.py tests/test_app_service.py tests/test_generate_match_demo.py -q -p no:cacheprovider
```

Final output:

```text
........................................................................ [ 38%]
........................................................................ [ 76%]
............................................                             [100%]
188 passed in 10.93s
```

0 failures, 0 skipped. The first seven-suite run had 187 PASS / 1 FAIL from the obsolete 63.5 m/s visualization fixture described above. After explicit authorization to update that test, the full command passed. No tests were skipped or removed, and the new physical gate was not weakened.

Added cases cover majority/tie priorities, unchanged strict default/explicit False, coordinate/source preservation, retained original role counts, duplicate/invariant rejection after normalization, raw-report provenance, 225 m/s rejection for PASS and TURNOVER, 0.11/0.14/0.15 m phantom passes, valid 10 m / 1 s PASS, 0.5 m close TURNOVER, exact 40 m/s and 1.5 m boundaries, configurable gates, rejected-owner history advancement and invalid threshold values. The original data-engine cases remain passing. Unit fixtures are synthetic, separate from the real check below.

## Direct real SNGS-060 Before / After

Executed on CPU, without saving/replacing any report/output artifact:

```python
from pathlib import Path
from backend.visualization import build_match_report

report = build_match_report(
    Path("outputs/unified_p04_pnlcalib/SNGS-060/frames.jsonl"),
    Path("outputs/unified_p04_pnlcalib/SNGS-060/run_summary.json"),
)
```

Exit 0; strict `json.dumps(report, allow_nan=False)` passed. Report covers **750 frames** and `source_jsonl` points directly to original PnLCalib JSONL, not a derived split file. Calling the loader without the opt-in flag still raises `track identity/role must be consistent` on this source, confirming the default remains strict.

Before values are read from the previously generated, unchanged TASK-P04-07 demo report; after values are computed in memory from original source:

| Metric | Before (role-split demo) | After (raw + majority + gates) |
|---|---:|---:|
| Input/report frames | 750 | 750 |
| Track groups including referees | 280 artificial segments | 99 original IDs |
| Reported player/keeper groups | 211 segments | 93 original IDs |
| Source tracks with role flicker | 12 (181 role transitions) | 12 normalized; no splitting |
| Candidate PASS | 14 | 5 |
| Candidate TURNOVER | 3 | 2 |
| Candidate events total | 17 | 7 |
| Events with endpoint speed >40 m/s | 7 | 0 |
| PASS with distance <1.5 m | 3 | 0 |
| Proximity-controlled frames | 379 | 380 |
| Team 0 / Team 1 controlled frames | 263 / 116 | 264 / 116 |
| Unknown ball frames | 33 | 33 |
| Known-ball rate | 95.6% | 95.6% |

The 12 normalized source IDs are 2, 10, 15, 22, 33, 34, 38, 55, 66, 70, 81, 87. Example original counts: track 10 player=475 / goalkeeper=3 resolves to player; track 15 player=46 / referee=294 resolves to referee; track 34 player=13 / goalkeeper=51 resolves to goalkeeper. Source IDs are preserved, not treated as real player identities.

Concrete removed examples:

| Frames | Kind | Endpoint distance | Endpoint speed | Gate |
|---|---|---:|---:|---|
| 13→15 | PASS | 18.04639502885155 m | 225.57993786064446 m/s | Speed |
| 582→585 | TURNOVER | 19.039038940575978 m | 158.65865783813652 m/s | Speed |
| 701→702 | PASS | 0.11594808123701553 m | 2.898702030925388 m/s | PASS distance |
| 716→717 | PASS | 0.14593647680220026 m | 3.6484119200550065 m/s | PASS distance |

The seven retained event keys (type/frame bounds/source track/destination track) exactly match the subset of the old report satisfying the new gates; no replacement events appeared. Their endpoint speeds are 10.815128, 33.920135, 6.043055, 13.799350, 4.384224, 30.246597 and 25.930071 m/s. These remain **candidates**, not verified passes/tackles. Role normalization restores track continuity but does not establish action accuracy or fix upstream identity switches.

SHA-256 before/after direct verification matched:

- Original frames.jsonl: `5e492fbc7e87060ad9fe46316f58254aee5a801eb6320751cda6c98b413f4eeb`
- Original run_summary.json: `e9e31eaa7f8740812e59b5921fe0cb5d91e00c1c6df5b0460c822843fcac6e44`

No demo regeneration was performed: the old demo report/video/mapping remain historical Before evidence. The prior script's optional role-splitting adapter was not changed in this task; direct `build_match_report` no longer needs that workaround. Updating that separate CLI behavior is outside this task's file ownership.
