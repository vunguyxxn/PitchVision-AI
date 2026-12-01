# TASK-P02-03 — Standalone Jersey Cropper and Track Team Voter

TASK ID: TASK-P02-03  
Assignee: Chat B2 / Codex — Parallel CPU Track  
Date: 2026-12-01 (Asia/Bangkok)  
Result: implementation and synthetic CPU unit checks PASS. No real inference, GPU work, video benchmark or model speed measurement was performed.

## Owned files

Created exactly these five files:

- `backend/cv/team/__init__.py`
- `backend/cv/team/cropper.py`
- `backend/cv/team/voting.py`
- `tests/test_team_voting.py`
- `docs/TASK_REPORT_CODEX_2.md`

No edits to pipeline, calibration, upstream, dependency files, benchmarks, shared task reports, PROJECT_STATE or CHANGELOG. The task's explicit file restriction overrides the general instruction to update shared state/changelog. No commit, push or remote creation. No model import/loading, new dependencies or calls to inference libraries. Runtime modules use NumPy and Python stdlib only; no OpenCV operation is needed for slicing or voting.

## Design and public API

### Jersey torso crop

`crop_jersey_torso(frame, bbox_xyxy, y_range=(0.15, 0.55), x_range=(0.20, 0.80), min_size=8)` returns an independent NumPy crop or `None`.

Ratios apply to the original player bbox before clamping the resulting ROI to image bounds. This preserves anatomical placement for partially offscreen players. Starts use floor and ends use ceil to cover fractional boundary pixels. Empty, reversed, nonfinite, fully offscreen and undersized regions return `None`; malformed shapes/configuration raise `ValueError`. The function accepts gray or multichannel arrays and preserves color order/dtype. It does not resize or convert the image. Convex interpolation avoids overflow from subtracting extreme finite bbox endpoints.

### Frame collapse guard

`detect_frame_collapse(frame_predictions, min_players=8, max_single_cluster_ratio=0.90)` counts only valid binary integer predictions 0/1. Missing, invalid, boolean and floating-point labels are ignored. At least eight valid predictions and a dominant share >=90% trigger collapse. Thresholds are configurable and inclusive.

`TrackTeamVoter.update_frame` runs the guard before any history mutation. A collapsed batch advances only stream frame ordering; it changes no votes, confidence, label, lock, or accepted-classification timestamp, and creates no new track histories. Therefore a rejected refresh remains due for retry. Existing stable labels remain available; unseen/insufficient tracks return `None`.

Supply raw **outfield** predictions only. Do not include keepers/referees, duplicate detections, cached labels or already-voted outputs as collapse evidence. The guard is deliberately conservative: a genuinely one-sided visible frame can be rejected, and a batch with fewer than eight valid predictions cannot establish frame-wide collapse. Sparse query skipping reduces the available evidence; later integration should collect coordinated sufficiently broad classification/refresh batches when full-frame collapse monitoring is required. Never fill skipped raw predictions with cached labels to manufacture evidence.

### Track consensus, lock and refresh

`TrackTeamVoter` constructor defaults:

| Parameter | Default |
| --- | --- |
| `window_size` | 30 accepted votes per track |
| `min_votes_for_label` | 3 |
| `min_majority_ratio` | 0.60 |
| `min_votes_to_lock` | 8 |
| `lock_majority_ratio` | 0.80 |
| `refresh_interval_frames` | 150; `None` disables refresh |
| `collapse_min_players` | 8 |
| `collapse_max_single_cluster_ratio` | 0.90 |

`update_frame(frame_id, track_ids, raw_team_ids)` accepts one row per currently visible outfield track, including `None` for skipped/failed classifications. Returns `{track_id: 0 | 1 | None}` for those tracks. Only valid binary integer votes enter bounded per-track deques. Tracks are independent. A unique majority must satisfy count and share thresholds; ties always return `None`, even when the configured threshold is 0.5. No random tie-breaking or identity guessing occurs.

`get_team_status(track_id)` returns a frozen `TrackTeamState(team_id, locked, vote_count, confidence)`. Confidence is the dominant vote fraction, not a calibrated model probability; it is `None` when there are no accepted votes. An unknown/low-count track can have a vote fraction but no assigned team.

`needs_classification(track_id, frame_id)` is a pure query: unlocked tracks return `True`; locked tracks return `False` until the configured refresh interval since their last accepted vote. Rejected/invalid predictions do not postpone refresh. The pipeline controls skipping; `update_frame` still accepts valid supplied votes for locked tracks, allowing periodic re-verification. Lock status is recomputed from the current window, so sustained accepted contradictory evidence can unlock and eventually relabel a track. A lock is not permanent identity ground truth.

Frame IDs must be nonnegative integers and increase strictly between `update_frame` calls. Track IDs must be unique nonnegative integers within each frame. Length/duplicate/order errors raise `ValueError` before any mutation, preventing double-counting and partial updates. NumPy integer IDs/labels are accepted.

Use `reset(track_id)` for retired/reused IDs and `reset()` on a new stream, seek, or classifier refit/cluster permutation. Histories are bounded per track; integration must retire tracks to bound the total number of stored IDs. A refit can permute binary cluster identities, so existing histories cannot safely survive it without explicit remapping/reset.

### Goalkeeper resolution

`resolve_goalkeeper_team(gk_pos, team0_positions, team1_positions, margin_ratio=1.15)` computes distances to the two team centroids and assigns the nearer team only if the farther distance is **strictly greater** than `margin_ratio * nearer_distance`. Equal/insufficient advantage, coincident centroids at the goalkeeper, nonfinite goalkeeper, or a team without any finite positions returns `None`.

Nonfinite player rows are excluded before centroids are computed. All positions must share coordinate system and units; prefer calibrated pitch positions, using pixels only when a consistent pitch set is unavailable. The resolver never mixes units or invents missing positions. Geometric proximity is a heuristic, not a guarantee of team membership, and is not evaluated on real keepers here.

## CPU verification

Exact requested command, run from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_team_voting.py -q -p no:cacheprovider
```

Full pytest output:

```text
...........................................................              [100%]
59 passed in 1.03s
```

0 failures, 0 skipped; runtime <5 seconds. Bytecode writes and pytest cache writes were disabled. No test failure occurred in this implementation run.

Tests cover exact crop ratios and independent copy, fractional/custom/gray crops, original-bbox clamping, tiny/empty/reversed/offscreen/nonfinite regions, invalid configs/shapes, collapse thresholds and invalid-label handling, unchanged locked/partial/new-track histories during collapse, low-count/tied/weak-majority UNKNOWN, 1–2 noisy flips in ten frames, automatic locking, 30-frame classification skipping, refresh boundaries and failed refresh retry, bounded window adaptation/unlocking, independent tracks, input atomicity/order/duplicates, reset, nearest-centroid vs nearest-player distinction, coordinate unit invariance, missing/nonfinite/ambiguous keeper cases and strict margin boundaries. All fixtures and labels are synthetic, with no mocked inference or model output presented as real results.

The 30-frame synthetic track needs **8** accepted classifications versus **30** when classified every frame: 22 fewer calls (73.3%) when refresh is disabled for this short example. This demonstrates query logic only; it does not claim any measured SigLIP latency or real-video throughput improvement.

A fresh Python subprocess test verifies that importing this package does not load `torch`, `ultralytics`, `transformers` or `sports.common.team`. Runtime inspection command:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python -B -c "import sys, platform, numpy; from backend.cv.team import TrackTeamVoter; print('Python:', platform.python_version()); print('NumPy:', numpy.__version__); print('CPU:', platform.processor()); print('Model modules loaded:', sorted({'torch', 'ultralytics', 'transformers', 'sports.common.team'} & set(sys.modules)))"
```

```text
Python: 3.11.3
NumPy: 1.26.4
CPU: Intel64 Family 6 Model 151 Stepping 2, GenuineIntel
Model modules loaded: []
```

## Proposed UnifiedCVPipeline integration

This snippet is for a subsequent authorized integration task; the parallel pipeline was not modified. `classify_crops` is the existing caller-supplied classifier, not imported or executed by this package or these tests. Build/fit that classifier separately and keep its binary cluster mapping stable.

```python
from backend.cv.team import (
    TrackTeamVoter, crop_jersey_torso, resolve_goalkeeper_team,
)

# Once per stream:
voter = TrackTeamVoter(refresh_interval_frames=150)

# Inside the future pipeline loop: current outfield tracks only.
# frame_id strictly increases; track_ids are unique integer tracker IDs.
raw_team_ids = [None] * len(track_ids)
pending_rows, torso_crops = [], []
for row, (track_id, bbox) in enumerate(zip(track_ids, outfield_boxes_xyxy)):
    if voter.needs_classification(int(track_id), frame_id):
        crop = crop_jersey_torso(frame_bgr, bbox)
        if crop is not None:
            pending_rows.append(row)
            torso_crops.append(crop)

if torso_crops:
    predictions = classify_crops(torso_crops)  # existing classifier, future wiring
    if len(predictions) != len(pending_rows):
        raise ValueError("classifier output/crop length mismatch")
    for row, prediction in zip(pending_rows, predictions):
        raw_team_ids[row] = prediction

# Integrated collapse gate runs BEFORE accepting any raw vote.
teams = voter.update_frame(frame_id, track_ids, raw_team_ids)
for track_id in track_ids:
    state = voter.get_team_status(int(track_id))
    # Export teams[int(track_id)] as null when UNKNOWN; preserve locked/confidence
    # in a future explicit schema extension where needed.

# Keeper resolution: use only finite positions of labeled outfield teammates,
# all in pitch meters (preferred). If unavailable, build ALL arrays in pixels.
keeper_team = resolve_goalkeeper_team(
    keeper_pitch_position_m, team0_pitch_positions_m, team1_pitch_positions_m
)
# keeper_team remains None for missing/ambiguous geometry.

# On tracker ID retirement/reuse:
voter.reset(retired_track_id)
# On new video / seek / classifier refit or cluster remapping:
voter.reset()
```

Crop rejection must keep the original row mapping and leave the raw label as `None`. The current pipeline's crop/classify callbacks and export schema require explicit future wiring for frame-aware skipping, row mapping, goalkeeper handling and optional status metadata. Team identities remain binary cluster IDs; no match/team identity is inferred by this module.
