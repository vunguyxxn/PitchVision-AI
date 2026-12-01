# SoccerTrack v2 attribution and modifications

Dataset: **SoccerTrack v2**, published by AtomScott and the SoccerTrack v2 authors. Official project: https://github.com/AtomScott/SoccerTrack-v2 ; dataset page: https://atomscott.github.io/SoccerTrack-v2/ ; paper: https://arxiv.org/abs/2508.01802 . The pinned dataset card requests citation to the paper when publishing results; it says a final citation is to be added. Do not invent a final citation or author list.

Source: https://huggingface.co/datasets/atomscott/soccertrack-v2 , release **v1.2**, commit **325bd4c57ee8e135ab652f3921d274526ada496b**, retrieved 2026-11-30. User accepted gated access conditions and configured authentication. No credentials, account names or tokens are retained in this record.

License: **Creative Commons Attribution 4.0 International**, https://creativecommons.org/licenses/by/4.0/ . Publisher declaration: https://github.com/AtomScott/SoccerTrack-v2/blob/main/LICENSE-DATA ; retained at docs/licenses/SoccerTrack-v2-LICENSE-DATA.txt. Data terms are distinct from MIT source code.

Only these three paired MOT clips and annotations were downloaded:

| Match / paper label | Source pair | Source frames, 0-based | Prepared excerpt |
|---|---|---|---|
| 117093 / M2 | mot/clips/117093.mp4 + mot/117093.txt | 2500..3299 | 100.00–132.00 s, 800 frames |
| 118575 / M3 | mot/clips/118575.mp4 + mot/118575.txt | 500..1299 | 20.00–52.00 s, 800 frames |
| 118576 / M4 | mot/clips/118576.mp4 + mot/118576.txt | 2500..3299 | 100.00–132.00 s, 800 frames |

Each prepared clip: 32 seconds, 25 fps, native 4096×1080. Changes: frame-index trim, removal of audio, H.264 CRF 18 re-encode and timestamps regenerated on a 25 fps grid. No crop, resize, stabilization or scene synthesis. GT frames were rebased by subtracting the source start; IDs and boxes retained unchanged. Source/output SHA-256, frame map and checks are in each provenance.json and benchmarks/soccertrack_preparation.json. Raw files and derivatives remain outside Git; no full-match video or entire dataset download.

Mapping applies to **paired MOT clips**, not full matches. MOT contains 22 player/goalkeeper identities per frame and no ball/referee/team/pitch annotations. MOT-to-full-match offset is undocumented; gsr/, ball/ and bas/ were not attached under an assumed offset. Full-release ball arrays are interpolated reconstructions, not dense independent measurements.

Sampled visual review shows static panorama, pitch markings and changing formations without broadcast cuts. Short set-piece transitions and tiny-ball visibility remain limitations. Strong distortion and spare foreground balls are distractors. All cameras are fixed; moving-camera coverage is missing. No exhaustive ball path labels were created.

Diagnostic images in outputs/team_features explicitly label GT boxes. Cluster colors are model outputs, not manual team labels or detector predictions. Retain attribution/modification records with shared derivatives. Nothing has been published or redistributed. Historical Drive quota failures remain recorded; canonical HF access now succeeds. Roboflow/DFL footage remains separate and unavailable pending its terms.

---

# SoccerNet Game State Reconstruction (SN-GSR-2024) attribution and modifications

Dataset: **SoccerNet Game State Reconstruction 2024**, published by the SoccerNet team (https://www.soccer-net.org/tasks/game-state-reconstruction). Official public task repository: https://huggingface.co/datasets/SoccerNet/SN-GSR-2024 , pinned revision **3cc710eb6d53a23350a3d2863311c1c0a2e645d7**, retrieved 2026-11-30 via selective HTTP range reads (no full split download; NDA-gated raw broadcast repositories were not accessed or bypassed).

Use scope: **Private local noncommercial research and internal evaluation only**, per publisher research-use FAQ (https://www.soccer-net.org/faq). Broadcast footage remains protected by its rights holders; no public redistribution, marketing demo publication, or Git tracking.

Six 30-second Main Broadcast Camera clips (750 frames @ 25 fps, 1920×1080) were assembled from official `img1/` JPEG sequences with `libx264` CRF 16 (`yuv420p`, 25 fps CFR) and paired unmodified `Labels-GameState.json`:

| Sequence | Group | Match (`game_id`) | Archive | Action | Cuts |
|---|---|---|---|---|---|
| `SNGS-021` | `demo` | 2 | `valid.zip` | Kick-off | 0 |
| `SNGS-060` | `demo` | 4 | `train.zip` | Kick-off | 0 |
| `SNGS-078` | `demo` | 5 | `valid.zip` | Clearance / transition | 0 |
| `SNGS-097` | `demo` | 6 | `train.zip` | Shots on target | 0 |
| `SNGS-187` | `demo` | 11 | `test.zip` | Corner / counterattack | 0 |
| `SNGS-040` | `challenge` | 3 | `valid.zip` | Corner (harsh pitch shadow) | 0 |

Provenance, SHA-256 hashes, cut-screening stats, and contact sheets are recorded in `datasets/manifest.json`, `benchmarks/broadcast_clips.json`, and per-clip `provenance.json`. All raw images, encoded clips, and label files are excluded from Git via `.gitignore`.
