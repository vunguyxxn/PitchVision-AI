# SoccerTrack v2 preparation and synchronization

## Access and source selection

Stored Hugging Face authentication was used by huggingface_hub in the project .venv. HfApi.whoami succeeded without printing its return value; download of the gated README succeeded. Only sanitized status/revision/filenames were saved. No token was printed, written to source/reports or passed as a shell argument.

Release v1.2 is pinned at `325bd4c57ee8e135ab652f3921d274526ada496b`. File inventory: benchmarks/soccertrack_hf_inventory.json. mot/README.md confirms that each mot/<match>.txt pairs with mot/clips/<match>.mp4, rather than full-match video. Only three such pairs were downloaded; no bulk snapshot call or full-half video download. Video total 890,405,566 bytes; GT total 18,575,071 bytes.

## Prepared clips

| Match | Source frames / duration | Selected source frames | Prepared clip | GT rows |
|---|---|---|---|---:|
| 117093 | 5,976 / 239.04 s | [2500,3300) | 800 frames / 32 s | 17,600 |
| 118575 | 6,000 / 240.00 s | [500,1300) | 800 frames / 32 s | 17,600 |
| 118576 | 5,975 / 239.00 s | [2500,3300) | 800 frames / 32 s | 17,600 |

All source/output videos: 4096×1080 @ 25 fps. MOT has 22 player/goalkeeper IDs per frame, no ball/referee/team/role/pitch labels. Artifacts: datasets/test_videos/soccertrack-<match>/{video.mp4,gt.txt,frame_map.json,provenance.json}. Native pixel geometry is preserved. Manifest records sources, release, terms, hashes and limits. Raw data/derivatives are ignored by Git.

## Exact mapping

All paired MOT inputs/outputs are **zero-based**. For clip index i=0..799:

```
source_clip_frame = start_frame + i
local_timestamp_seconds = i / 25
source_clip_timestamp_seconds = (start_frame + i) / 25
local_gt_frame = source_gt_frame - start_frame
```

FFmpeg decodes by frame index with trim, then sets timestamps using `setpts=N/(25*TB)` and 25 fps CFR. No timestamp-only seeking, resize or spatial crop. Outputs were fully decoded: exactly 800 frames each. GT coverage, unique frame/ID pairs, dimensions, FPS and every explicit frame-map entry were checked. Three source/output images per clip were compared: mean absolute pixel difference 1.30–2.92 on 0–255 channels after lossy encoding. This verifies preparation correspondence by construction plus sampled image agreement, not the original manual annotation's accuracy.

Initial passthrough timestamps failed: 799 decoded frames despite header count 800, FPS 25.031289 and duration 31.96 s. Failure records remain in benchmarks/soccertrack_preparation_initial.json. Corrected CFR recipe passed for all three; failed artifacts were not counted as prepared.

Do not attach full-match ball/GSR/BAS: published frame bases and stream starts differ, and MOT-to-half offset is undocumented. Full-match release notes disclose interpolation/quantization and some alignment limits. No missing offset was invented. Current benchmark-ready GT scope is player/goalkeeper MOT boxes/identities only.

## Review and reproduction

Contact sheets and GT overlays were inspected. Matches 117093/118576 use 100–132 s to avoid long earlier set-piece waits; 118575 uses 20–52 s with visible changes of play. All are fixed panorama with curved-line distortion and tiny distant ball/players. Spare balls outside the pitch are distractors. Pitch markings and changing formations are visible; no exhaustive ball visibility/play-state labels were created. Moving-camera coverage remains NOT TESTED.

From the project root, using already-approved HF authentication:

```powershell
.\.venv\Scripts\python scripts\prepare_soccertrack.py
.\.venv\Scripts\python scripts\prepare_soccertrack.py --no-download
.\.venv\Scripts\python scripts\check_team_features.py
.\.venv\Scripts\python scripts\run_dataset_preflights.py
```

Preparation downloads only six selected files, or reuses cached pairs. --matches limits selection; --start-frame overrides per-match starts and updates provenance. Rebuilds overwrite only project-owned prepared derivatives. Component test uses real GT crops, not detector predictions. Final command currently returns 2 due unresolved checkpoint clearance and persists all eighteen attempts.
