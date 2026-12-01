# TASK-P04-04 — CPU Radar and Analytics Report Builder

Date: 2026-12-01 (Asia/Bangkok). Standalone implementation and synthetic CPU checks completed.

Created exactly five owned repository files:

- `backend/visualization/__init__.py`
- `backend/visualization/radar.py`
- `backend/visualization/report_builder.py`
- `tests/test_visualization_report.py`
- `docs/TASK_REPORT_CODEX_7.md`

No edits to CV, data engine, analytics, shared state/task reports, benchmarks, configs or dependencies. No GPU/model operations, new dependencies, commit or push. Shared PROJECT_STATE/CHANGELOG were left untouched under the explicit ownership restriction.

## Radar

`RadarConfig` defaults to 105x68 m, 630x408 inner pixels and 24 px padding. `draw_fifa_pitch` returns uint8 BGR with shape (456,678,3). Meter-to-pixel scaling is isotropic (6 px/m by default); custom canvas ratios are letterboxed rather than distorting circles. Markings include boundary, halfway line, 9.15 m circle, center spot, 16.5x40.32 m penalty boxes, 5.5x18.32 m goal boxes and 11 m spots. Coordinates are rounded only at rasterization.

`render_radar_frame` shows OBSERVED as filled circles and ESTIMATED as hollow rings, team/unknown/referee colors, optional track labels and a white ball. Missing/invalid/nonfinite/out-of-pitch points are omitted. Invalid calibration suppresses all points and optional Voronoi tint, even if stale coordinates exist. Badge is CAL: OK, CAL: FLOW (EST), or CAL: MISSING. A supplied owner grid uses a subtle nearest-neighbor tint; it remains geometric Voronoi visualization, not Pitch Control. Inputs are not mutated.

`compose_radar_overlay` resizes with preserved aspect ratio, bounds the result for tiny frames and alpha-blends at bottom center onto a copy. Neither broadcast image nor radar is modified.

## Report contract and honesty

`build_match_report(frames_jsonl_path, run_summary_path=None)` reuses the existing loader, cleaner and all player/team/tactical/event modules. It does not import pipeline code or read media/models. Summary top-level pitch_length_m/pitch_width_m override the 105x68 m default; invalid dimensions are rejected. Coordinates are assumed to already use those units/dimensions, never rescaled silently.

Top-level schema_version=1 keys: source_jsonl, pitch_dimensions_m (`length`, `width`), summary_meta, players, teams, tactical_spatial, possession, events, passing_networks, honesty_notes. Player and team maps use string IDs for stable JSON round trips. Each player entry contains track_id, role, team_ids_seen and analytics; team IDs are not forced into one identity when track labels changed. Goalkeeper tracks have player metrics, while referees are excluded from the player report. Team spatial metrics and possession use cleaned, finite, assigned outfield positions only. Untracked detections cannot establish a track owner.

The player heatmap is recomputed through the existing heatmap function with the actual report pitch dimensions, replacing the legacy 120x70 function default without editing analytics. Cleaning rejects physical outliers before downstream team shapes/possession. Invalid calibration contributes no geometry and UNKNOWN possession. Team frame counts retain invalid frames in the denominator; geometric aggregates use only sufficiently visible valid frames.

Team lines use an explicit +X reference for both teams because match attack directions are not supplied. These are reference-axis medians, not claimed real defensive/attacking assignments. Voronoi aggregates retain valid-frame counts and equal-frame mean shares; insufficient evidence yields null shares.

Ball possession accepts usable calibrated OBSERVED/ESTIMATED ball coordinates, irrespective of detected=False on coasting. This does not promote ESTIMATED to detection evidence: scope notes explicitly identify estimated support. Missing ball/frame evidence still breaks candidate transfers under the existing event engine. PASS/TURNOVER events retain exact frames/timestamps, supporting coordinates/track IDs and heuristic confidence/scope notes. Passing networks remain candidate graphs, not verified match actions.

`honesty_notes` collects assumption, window scope, visibility, geometric-method and event-confidence notes. No full-match totals, unseen formations or real player identities are inferred. Metrics are conditional on calibration quality and input evidence, with EMA attenuation inherited from the cleaner. The supplied run summary is retained under summary_meta; nonfinite metadata becomes null. The final dict has string keys, JSON-native values and strict allow_nan=False validation. `save_match_report` validates strict JSON before opening its output path.

## Tests

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_visualization_report.py -q -p no:cacheprovider
```

Final output:

```text
....................                                                     [100%]
20 passed in 2.16s
```

0 failures, 0 skipped; <3 s. Initial 18 cases passed in 1.91s; two extra checks added physical-outlier exclusion and coasted-ball semantics, producing the final result above. No test failure occurred. Tests are synthetic CPU checks, not real inference or match-accuracy evidence. Coverage includes pitch landmarks/scale, observed vs estimated pixels, Voronoi tint, calibration suppression, bounds/nonfinite points, independent overlay copies/tiny frames, invalid settings, isolated import excluding model libraries, and strict JSON save/round trip.

The 20-frame synthetic fixture has two four-player outfield teams, one goalkeeper and one referee, moving at 1 m/s, one candidate PASS and two MISSING-calibration frames. It verifies 18 valid team-shape/Voronoi frames, 13 controlled/5 free/2 unknown possession frames, one PASS from track 1 to 2 (frames 4 to 10), nine reported player/keeper tracks, null invalid geometry and no fabricated metrics. Custom pitch dimensions map heatmaps correctly; empty/all-missing input yields null metrics and no events. No real video or weights were accessed.

## Interface

```python
from pathlib import Path
from backend.visualization import (
    render_radar_frame, compose_radar_overlay, build_match_report, save_match_report,
)

radar = render_radar_frame(frame_dict)
overlay = compose_radar_overlay(broadcast_frame_bgr, radar)
report = build_match_report(Path("frames.jsonl"), Path("run_summary.json"))
save_match_report(report, Path("match_report.json"))
```

No pipeline integration or frontend/API implementation is included in this standalone task.
