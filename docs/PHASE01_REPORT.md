# Phase 01 execution report — current follow-up

## A. Executive Summary

Existing project continued without reinitialization. HF authentication/access succeeded without token output. Three 32-second SoccerTrack clips with synchronized MOT ground truth prepared. Actual upstream team-feature inference passed execution on all three; original detector baseline still blocked by checkpoint clearance. **Phase 01 INCOMPLETE; Phase 02 not authorized.**

## B. Environment Report

Existing Python 3.11.3 CUDA venv reused; no dependency/driver changes. RTX 3050 Laptop 6 GB, PyTorch 2.6.0+cu124, local FFmpeg 7.1. uv pip check passes. Details: ENVIRONMENT.md, uv.lock and environment.json. Stored HF credentials consumed inside huggingface_hub; no secret/account information in reports.

## C. Repository Audit

Sports commit e93359011b2b968a5ef0465613bf6a34f098c885 retained, unchanged. No algorithm rewritten. Dataset metadata revealed MOT clip indexes are zero-based and distinct from full-match video conventions, with no documented full-match offset. Current GT has no ball/referee/team/pitch labels. Read ROBOFLOW_AUDIT and DATASET_PREPARATION for source details.

## D. Implementation Report

New: scripts/soccertrack_utils.py (GT/indexing helpers), prepare_soccertrack.py (selective pinned download and extraction), check_team_features.py (real GT-crop component check), run_dataset_preflights.py (18 distinct recorded CLI cases), tests/test_soccertrack.py (5 actual-data tests), docs/DATASET_PREPARATION.md and sanitized benchmark evidence. Updated .gitignore, manifest, attribution, baseline JSON, README, licenses, reports, PROJECT_STATE and CHANGELOG. Existing architecture/adapter preserved.

## E. Model Report

Official Google SigLIP at pinned revision 7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed ran real CUDA embedding inference through upstream TeamClassifier. Three original YOLO checkpoints remain BLOCKED for unresolved exact artifact grants. Further third-party uploads were not treated as authoritative or downloaded. No paid key/service, project-wide license decision, redistribution or replacement pipeline.

## F. Video Test Results

SoccerTrack v2, release v1.2, commit 325bd4c57ee8e135ab652f3921d274526ada496b, CC BY 4.0. Downloaded only 3 paired MOT clips plus GT (890,405,566 video bytes and 18,575,071 GT bytes).

| Match | Source interval | Prepared video | Synchronized GT | Six original modes |
|---|---|---|---|---|
| 117093 / M2 | 100-132 s | 4096x1080 / 25 fps / 800 frames | 17,600 rows / 22 IDs | All BLOCKED/exit 2 |
| 118575 / M3 | 20-52 s | 4096x1080 / 25 fps / 800 frames | 17,600 rows / 22 IDs | All BLOCKED/exit 2 |
| 118576 / M4 | 100-132 s | 4096x1080 / 25 fps / 800 frames | 17,600 rows / 22 IDs | All BLOCKED/exit 2 |

Exact frame-index trim, identity spatial transform, zero-based GT rebasing, frame maps, hashes, full decode and sampled source-image comparison verified. Fixed panorama, sampled play activity/markings observed; tiny ball and spare-ball distractors remain. Moving-camera coverage not obtained. No full-match ball/GSR labels attached under an invented offset. Original DFL footage rights remain unresolved.

## G. Baseline Performance

No original detector-generated videos or measured pipeline CV/FPS metrics. 2,400 available frames do not mean 2,400 inferred frames. Separate actual component result: 176 fit crops and 66 predictions per match on CUDA; all three execution PASS. Peak torch allocations about 515 MB; detailed per-match timings/predictions in team_features_real.json. No team accuracy labels; prediction frames overlap fitting samples. Visual review found blue/white jerseys mixed in one cluster, so execution PASS does not mean accurate separation. No mAP/HOTA/IDF1/coordinate error generated.

## H. Problems and Limitations

Dataset access blocker resolved. Remaining: exact original checkpoint clearance, original DFL footage rights, original six-mode inference/output/metrics, adapter parity and moving-camera coverage. MOT GT is boxes/IDs only; no documented mapping to full-match labels. Initial timestamp recipe failed 799 vs 800 decoded frames, preserved and corrected. Dependency FutureWarnings and first-run warm-up remain visible.

## I. Test Results

Combined command: project .venv python -m pytest tests E:/PitchVision-References/sports/tests E:/PitchVision-References/sports/examples/_tests -q --import-mode=importlib --junitxml=benchmarks/tests.xml.

**186 passed, 1 skipped, 12 warnings in 77.52 s**, exit 0. Upstream 162; project 24 passes plus detector-inference skip. Five new cases validate actual source/output GT and video counts/mapping and reject missing coverage. Real TeamClassifier run is separate, not a mocked test. Preparation and component script exit 0; 18 pipeline preflights persist BLOCKED/2. Initial failed preparation evidence retained.

## J. Phase 01 Checklist

| Item | Status |
|---|---|
| Independent main repository, audited/pinned upstream | PASS |
| Reproducible environment, imports/device/dependency checks | PASS |
| License audit and preserved notices | PASS, with unresolved checkpoint artifacts |
| Stored HF auth and gated data access | PASS |
| Three distinct-match 32-second clips and corresponding MOT GT | PASS |
| Native pixel geometry, exact frame/timestamp rebasing, hashes | PASS |
| Actual upstream SigLIP/team component inference | PASS execution; accuracy unverified/visual issue |
| Full original model set and six-mode inference | BLOCKED |
| Original detector output videos / CV observation metrics | BLOCKED |
| Adapter acceptance/parity and original DFL baseline | BLOCKED |
| Moving-camera robustness / full ball/pitch ground truth mapping | NOT TESTED |
| Appropriate tests/docs/current handoff | PASS |

## K. Next Phase

Remain in Phase 01. Resolve exact checkpoint grant or a fully compatible lawful model set; run unchanged upstream and preserve real output/data, then validate adapter and instrumentation. Obtain moving-camera sample if available. Only reassess transition when original DoD is satisfied with actual evidence.
