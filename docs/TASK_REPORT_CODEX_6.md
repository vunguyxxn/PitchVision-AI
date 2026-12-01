# TASK-P04-03 — CPU Tactical Geometry and Candidate Ball Events

Date: 2026-12-01 (Asia/Bangkok). Standalone implementation and synthetic CPU tests completed.

Only these five owned files were created/updated:

- `backend/analytics/tactical.py` (new)
- `backend/analytics/events.py` (new)
- `backend/analytics/__init__.py` (existing player/team exports preserved; new exports added)
- `tests/test_tactical_events.py` (new)
- `docs/TASK_REPORT_CODEX_6.md` (new)

No edits to CV, existing player/team implementations, data engine, shared state/reports, configs, benchmarks or dependencies. NumPy and stdlib only; no CV/SciPy/model imports, GPU use, commit or push. Shared PROJECT_STATE/CHANGELOG were left untouched under the explicit ownership restriction.

## Semantics

- Voronoi uses nearest Euclidean player distance at cell centers of the configured 105x68 m reference pitch, default grid 21x14, rows=y/columns=x. Each team needs >=3 finite positions. Exact ties retain owner -1 and contribute half a cell to each share. Shares sum to one; this is sampled geometric area, not an exact polygon integration or velocity-based Pitch Control. Nonfinite rows are excluded. No unseen players or formations are inferred.
- Team lines need >=4 finite visible positions by default. The 10/50/90th percentiles are taken on the attacking axis and returned in original pitch X coordinates. Direction -1 reverses defensive/attacking ordering; depth remains nonnegative. Caller supplies one team's outfield positions and correct direction.
- Possession is a pitch-meter proximity heuristic. Missing/nonfinite ball gives UNKNOWN; callers must pass None for source MISSING/INVALID. Only finite players with binary known teams can own the ball. No eligible player within radius gives FREE_BALL, following the specified rule; this is lack of proximity support, not proof that unseen players cannot control it. Opponent margin pressure gives CONTESTED with no owner. Duplicate track IDs and malformed/order/config inputs are rejected.
- Summaries are frame-weighted over the supplied window. Known-ball rate includes controlled/contested/free frames. No controlled frames gives null controlled shares; empty input gives null known-ball rate.
- Events use consecutive same-track/team CONTROLLED spells of >=3 frames. Candidate release/reception bounds are the exact final/first samples of successive qualifying spells. Short touches are ignored; same-track re-control produces no event. Transfers are allowed across known FREE_BALL/CONTESTED flight within <=3 s. UNKNOWN and absent frame IDs break evidence history, even within 3 s; no transfer is fabricated across missing ball observations. Gaps >3 s also break history.
- PASS uses sender's team; TURNOVER uses recipient's team. Distances use release/reception ball coordinates. BallEvent adds optional supporting release/reception coordinates, scope_note and confidence_note to the required fields. Confidence is the documented heuristic `min(hold_lengths)/(min(hold_lengths)+min_hold_frames)`, not a calibrated probability. Every generated event remains explicitly a candidate transfer, not a verified touch/pass or identity.
- Passing networks use PASS events for the requested binary team only, deterministic directed edge/node ordering, exact counts, and means over available distances (null when none are known). Track IDs never imply real player identities. No whole-match totals are inferred from the supplied window.

## Verification

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_tactical_events.py tests/test_analytics.py -q -p no:cacheprovider
```

Final output:

```text
..................................................                       [100%]
50 passed in 1.67s
```

23 new tactical/event cases plus all 27 existing analytics cases; 0 failures, 0 skipped. Tests are synthetic CPU checks, not real inference or event-accuracy claims. They cover symmetric/tied Voronoi, visibility guards, attack directions, finite filtering, control/contest/free/unknown boundaries, stable PASS/TURNOVER with exact frames/times/coordinates, ignored noisy touches, long/unknown/unrecorded gaps, same-player re-control, exact transfer-time limit, summary denominators, directed network counts/distances, preserved exports and isolated import checks excluding torch/cv2/scipy/ultralytics/transformers.

Initial exact run: 50 passed in 2.11s, slightly above the target under the shared CPU workload. A duration check passed in 1.87s, with the two fresh-interpreter import checks taking 0.64/0.63s. Final exact command passed in 1.67s as recorded above. No test failure occurred; runtime can vary with concurrent CPU load. No tests or assertions were removed to reach the target.

## Interface example

```python
from backend.analytics import (
    compute_voronoi_space_control, compute_team_lines, estimate_frame_possession,
    summarize_possession, detect_ball_events, build_passing_network,
)

space = compute_voronoi_space_control(team0_positions_m, team1_positions_m)
lines = compute_team_lines(team0_positions_m, attack_direction=1)
# Supply calibrated, valid pitch coordinates only; otherwise ball_position_m=None.
possession = estimate_frame_possession(frame_id, timestamp_s, ball_position_m, players)
summary = summarize_possession(ordered_possession_frames)
events = detect_ball_events(ordered_possession_frames)
network = build_passing_network(events, team_id=0)
```
