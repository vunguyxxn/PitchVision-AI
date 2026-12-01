# Roboflow Sports source audit

Audit date: 2026-11-30 (Asia/Bangkok). Source: https://github.com/roboflow/sports, branch main, commit `e93359011b2b968a5ef0465613bf6a34f098c885`. Separate reference checkout: `E:/PitchVision-References/sports`. No nested repository, vendoring or old Football Analyst code. Source license: MIT, copyright 2024 Roboflow; full notice retained in docs/licenses/roboflow-sports-MIT.txt.

## Evidence read

Paths below are relative to the exact upstream commit; links are immutable.

- [README and installation](https://github.com/roboflow/sports/blob/e93359011b2b968a5ef0465613bf6a34f098c885/README.md), LICENSE, pyproject.toml: Python >=3.11, setuptools package sports 0.1.0. Direct dependencies: numpy, opencv-python, protobuf, scikit-learn, sentencepiece, supervision, torch, tqdm, transformers, umap-learn. No detection network is implemented in the sports package itself.
- [Soccer implementation](https://github.com/roboflow/sports/blob/e93359011b2b968a5ef0465613bf6a34f098c885/examples/soccer/main.py): all six modes and rendering; README, requirements.txt and setup.sh read separately. Example extras are ultralytics and gdown. setup.sh is Bash and uses three fixed Drive model IDs plus five demo video IDs; no checksum/license manifest accompanies those downloads.
- sports/common/ball.py: BallTracker and BallAnnotator.
- sports/common/team.py: TeamClassifier and create_batches.
- sports/common/view.py: ViewTransformer and homography rank validation.
- sports/configs/soccer.py: 32 vertices, labels, edges and pitch dimensions in centimeters.
- sports/annotators/soccer.py: draw_pitch, draw_points_on_pitch and other pitch rendering functions.
- Three training notebooks: inspected JSON cell sources only, excluding embedded images and outputs. They train player yolov8x at 1280 (dataset v10), ball yolov8x at 1280 (dataset v2), and yolov8x-pose at 640 (dataset v12). This does not establish the architecture/hash of the Drive bytes.
- tests/unit/{common,configs,annotators}, tests/test_soccer_annotators.py, tests/conftest.py, examples/_tests/test_team_crops.py and CI workflow: test tree inventoried; fixtures and relevant team/crop tests read. Team model calls are mocked in unit tests. No inference benchmark with real weights/video is provided by these tests.

## Source findings

| Function | Actual behavior | Reuse / limitation |
|---|---|---|
| Player detection | Local ultralytics.YOLO, imgsz=1280; class IDs ball=0, goalkeeper=1, player=2, referee=3 | Reuse model and generator; checkpoint class mapping still needs runtime verification |
| Pitch detection | Local pose YOLO; default model input size, labels 32 keypoints | Reuse; no per-venue calibration or temporal stabilization |
| Player tracking | supervision.ByteTrack(minimum_consecutive_frames=3), all player-model detections | No appearance re-ID, persistent match identity, shot reset or moving-camera compensation; IDs can fragment after occlusion |
| Ball detection | InferenceSlicer 640x640, overlap filter NONE, NMS 0.1 | Multiple crops per frame; small ball, blur and distractors remain challenging |
| Ball tracking | Buffer 20; select detection closest to average of recent detection centers | No velocity model, 3D flight or identity/recovery; empty input produces empty output; historical distractors can bias centroid |
| Team classification | Sample every 60 frames, collect player crops; SigLIP mean patch embeddings → UMAP(3) → KMeans(2) | Reuse; per-video fit, arbitrary cluster labels, no semantic club names or fixed random_state; needs enough representative crops |
| Goalkeeper team | Nearest team centroid in image pixels | Heuristic; omitted when both team clusters absent, not identity evidence |
| Radar | Team classification + player tracking + pitch model; bottom-center boxes projected to schematic | Does not run dedicated ball pipeline; excludes ball from merged players/keepers/referees; no ball analytics |
| Coordinates | cv2.findHomography then perspectiveTransform | Rank check rejects degeneracy but does not prove accuracy; no reprojection gate or uncertainty |
| Video | Generator yields annotated ndarray; main writes video and opens cv2.imshow | Headless adapter needed; no structured record API |

Radar uses `(x > 1) & (y > 1)` to select keypoints, rather than an explicit keypoint confidence threshold. Fewer than four useful, non-degenerate correspondences can terminate the generator. No frame-level recovery exists in the original loop. Homography uses a planar assumption; airborne ball coordinates would not be true ground position even if added. Default schematic is length 120 m, width 70 m with fixed geometry; dimensions are not measured from the input venue.

Camera constraints: wide/high view with enough visible pitch markings; close-ups, cuts, severe pan/zoom, lens distortion, occlusions and off-screen players are unhandled. ByteTrack operates in image coordinates; camera motion changes positions independently of player motion. Team sampling can span unrelated shots. Tests demonstrate numerical contracts, not match robustness.

## Integration boundary

Direct reuse: pitch configuration/rendering, BallTracker, TeamClassifier, ViewTransformer, upstream generators and supervision types/tracker/slicer. Adapter responsibilities: pin verification, model path/device selection, model lifecycle, headless I/O, explicit failures and run metadata. New later work: structured per-frame data, calibrated validity checks, stable identities, benchmark instrumentation and analytics. No algorithms were rewritten or tuned in Phase 01.

Original baseline is BLOCKED by asset rights, not established as working. The local adapter is a draft pending unchanged-upstream baseline and parity comparison; it is not accepted as a validated integration.

## Upstream installation / tests

Official instructions use `pip install git+https://github.com/roboflow/sports.git`, then example requirements and `./setup.sh`. PitchVision pins the commit, translates setup into a license-aware Python downloader and uses a lock. Official tests use `uv pip install -e . --group test` and `uv run --no-sync pytest`; CI runs tests/ and examples/ separately. Actual local results are recorded in PROJECT_STATE and benchmarks, including mocks and skipped inference.
