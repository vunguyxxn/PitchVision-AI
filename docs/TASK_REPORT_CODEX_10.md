# TASK-P04-07 — Real SNGS-060 CPU Product Demo

Date: 2026-12-01 (Asia/Bangkok). Final real demo **completed, exit 0**, using already-computed PnLCalib tracking. No inference was run by this task.

## Scope and files

Created `scripts/generate_match_demo.py`, `tests/test_generate_match_demo.py`, this report, and generated artifacts only under `outputs/demo_reports/SNGS-060/`. No edits to backend, original PnLCalib output, benchmarks, configs, dependencies or shared reports. No GPU/model imports, installation, commit or push.

The CLI composes JobStore/PitchVisionService for registration, cached report, vi/en tactical Markdown, three grounded QA samples, synchronized CPU radar export and job completion. Contact-sheet assembly alone uses CPU OpenCV/NumPy: two decode passes establish actual frame count and sample six real output indices. `--skip-video` omits both video/contact export; `--max-frames` limits radar only, while report/QA still cover the full JSONL. Optional `--db` defaults inside output-dir. Source/output collisions are rejected and source SHA-256 is checked before/after.

## Real-data incompatibility and transparent adapter

The initial exact real command exited 1 at `load_tracks_from_jsonl`: `ValueError: track identity/role must be consistent`. Read-only inspection found 12 source IDs with changing player/referee/goalkeeper labels: 2, 10, 15, 22, 33, 34, 38, 55, 66, 70, 81, 87. For example source ID 10 has player samples in frames 3–482 and goalkeeper samples in frames 308–481. No backend validation was bypassed and no source label was rewritten.

The permitted script now writes a thin derived-input adapter inside the demo folder: split each source track at every role transition, preserve its original first segment ID, assign IDs above the source maximum to later segments, and record source ID, analysis ID, exact frame bounds, role and sample count. Coordinates/team IDs/frame IDs/timestamps remain unchanged. There are **181 role transitions**, **280 role-consistent segments** including referee segments, and **211 player/keeper analysis segments** in the report. These are technical segment IDs, not 211 real players. This fragmentation conditions workload/event statistics and can produce artificial transfer identities; counts are not accepted as verified football actions.

Files `frames_role_segments.jsonl` and `track_role_mapping.json` contain the derived rows and reversible mapping. Report `source_jsonl` points to derived input; `summary_meta.source_jsonl_original` and `summary_meta.track_role_mapping` retain original provenance. An honesty note is added to the cached report before Markdown/QA generation. All core cleaning/analytics/rendering remain delegated to existing backend modules. This adapter is a demo compatibility measure, not a fix to CV identity/role consistency.

## CPU tests

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_generate_match_demo.py -q -p no:cacheprovider
```

Final output:

```text
.......                                                                  [100%]
7 passed in 1.64s
```

0 failures, 0 skipped; <3s. Initial six synthetic checks passed in 1.47s; added a role-change/provenance regression and obtained seven passing checks. No unit-test failure occurred. Tests cover CLI outputs, real synthetic MP4 decoding **10/10**, 3x2 contact grid/indices, QA support/refusal, COMPLETED state, input hashes, max-frame limits, skip-video/custom DB, empty evidence, collisions, bad inputs and role transitions. Synthetic video tests are not real inference claims.

## Real execution and outputs

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -B scripts/generate_match_demo.py --video datasets/demo/SNGS-060/video.mp4 --frames-jsonl outputs/unified_p04_pnlcalib/SNGS-060/frames.jsonl --run-summary outputs/unified_p04_pnlcalib/SNGS-060/run_summary.json --output-dir outputs/demo_reports/SNGS-060
```

Final run: **55.619 seconds, exit 0**, CPU only, `inference_executed=false`, job `74d1e0b3-90a7-4ab2-9d4b-f86cb90e4aa2` COMPLETED. SQLite retains the first FAILED job and error rather than deleting failure evidence.

Generated in `outputs/demo_reports/SNGS-060/`:

- `match_report.json` — strict JSON, 750 report frames.
- `tactical_report_vi.md`, `tactical_report_en.md` — evidence reports with scope limits.
- `qa_samples.json` — possession supported, workload/sprint supported, xG refused with Master §18; all three expectations met.
- `radar_overlay.mp4` — actual full decode **750/750 frames**, 1920x1080, 25 FPS; service independently verifies encoded frame count before publication.
- `radar_contact.jpg` — 1920x772 BGR raster, 3 columns x 2 rows; sampled actual frames **0, 150, 300, 449, 599, 749**, labeled **0.00, 6.00, 12.00, 17.96, 23.96, 29.96 s**.
- `pitchvision.db` — persisted job/artifact paths; `demo_summary.json` — timings, input hashes, QA checks, frame verification and paths.
- `frames_role_segments.jsonl`, `track_role_mapping.json` — explicit compatibility inputs/provenance described above.

Visual QA: inspected the actual contact image. Radar appears bottom-center in all six panels with pitch markings/status badge; observed tracks are present in later panels, and frame 0 has no fabricated player dots before tracks initialize. The contact view is for placement/visibility inspection, not independent calibration/identity accuracy validation. Inputs remain research-only local media; no publication or redistribution was performed.

## Real analytics (conditional on supplied evidence)

Window: **0.00–29.96s**, 750 frames. Calibration input status counts: **749 OK, 1 TEMPORAL_TELEPORT_REJECTED**. The task did not recompute or independently validate the earlier 0.55 m MAE claim.

Possession is frame-weighted proximity support, including usable estimated positions:

| Metric | Value |
|---|---:|
| Controlled frames | 379 |
| Team 0 / Team 1 controlled frames | 263 / 116 |
| Shares of controlled frames | 69.39313984168865% / 30.606860158311346% |
| Contested / Free ball / Unknown | 31 / 307 / 33 |
| Known-ball rate | 95.6% |

Visible outfield shape medians (not whole-team formations):

| Team | Valid frames | Median width m | Median length m | Median compactness m | Median hull area m² |
|---|---:|---:|---:|---:|---:|
| 0 | 675 | 27.6066 | 26.7997 | 12.0289 | 455.4834 |
| 1 | 611 | 26.4461 | 23.3778 | 12.0047 | 392.6406 |

Geometric Voronoi: **661 valid frames**, mean shares **0.6078040898659011 / 0.39219591013409905**. This is visible nearest-player geometry, not velocity-based Pitch Control. +X reference median line X coordinates: team 0 **46.893 / 54.888 / 64.989 m**; team 1 **39.380 / 50.090 / 58.992 m**. Real attack direction was not inferred.

Top observed player segments by EMA-cleaned window distance (rounded here; JSON retains exact values):

| Analysis track | Distance m | Max speed m/s | Sprints |
|---|---:|---:|---:|
| 28 | 54.1178 | 9.1943 | 0 |
| 36 | 49.0104 | 8.8132 | 0 |
| 30 | 48.7002 | 8.5001 | 0 |
| 44 | 41.8305 | 8.3819 | 0 |
| 50 | 39.4231 | 7.1434 | 0 |

Sprints require sustained >=7 m/s for >=0.5s; isolated maxima do not establish sprints. No real-player names or full-match totals are claimed. Gaps/role splits/physical filtering/EMA reduce reported distance coverage.

Candidate events: **14 PASS, 3 TURNOVER**, with supporting frames/time/coordinates/confidence in JSON. Example: candidate PASS track 19→8 at **0.52→0.60s**, **18.04639502885155 m**, heuristic support 0.625. That abrupt displacement illustrates why proximity transfers are only candidates: no ball-flight-speed gate or independent touch validation is performed by the existing event engine. No verified pass count or action accuracy is claimed.

## Read-only verification

All three source hashes matched before/after; exact values are stored in demo_summary.json:

- Video: `58c6179f0f4b9a88037ce33b687d93aed8924c5582f636b61a48b0af5fe18739`
- Original frames.jsonl: `5e492fbc7e87060ad9fe46316f58254aee5a801eb6320751cda6c98b413f4eeb`
- Original run_summary.json: `e9e31eaa7f8740812e59b5921fe0cb5d91e00c1c6df5b0460c822843fcac6e44`

The task demonstrates existing-data product assembly, not new CV inference or verified tactical ground truth. Role consistency and candidate-event validation remain follow-up quality issues outside this task's authorized backend scope.
