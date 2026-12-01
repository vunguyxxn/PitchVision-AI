# Architecture — PitchVision AI (Phase 11)

PitchVision AI prioritizes verifiable football analytics. CV is the measurement layer, not a substitute for verified football data; null/missing metrics are preserved rather than fabricated.

| Layer | Responsibility | Current state |
|---|---|---|
| Video Input | Decode, validate metadata and source rights | Verified: 5 Main Broadcast demo + 1 challenge + 3 panorama benchmark clips (`datasets/manifest.json`) |
| Computer Vision Engine | Single-pass local model loading, pluggable detection/tracking/team/ball/pitch stages, structured JSONL export | `backend/cv/pipeline/{schema,models,exporter,unified}.py` + `backend/cv/tracking/` (CMC + SceneCut) + `backend/cv/team/` + `backend/cv/ball/` |
| Pitch Mapping | Keypoints, lines, and planar homography in FIFA `105×68 m` | `--calibrator pnlcalib` (`backend/cv/calibration/pnlcalib_adapter.py`, `0.55–0.83 m` cleaned MAE) & `--calibrator yolo` (`backend/cv/calibration/engine.py`) with teleport guard & LK optical-flow fallback |
| Football Data Engine | Timestamped detections, tracks, teams, and canonical role-resolved trajectories | `backend/data_engine/` converting `frames.jsonl` into physical pitch metrics with strict `OBSERVED`/`ESTIMATED`/`INVALID`/`MISSING` semantics |
| Football Analytics Engine | Player workload, team shape, Voronoi/lines, possession, pass/turnover events, passing networks | `backend/analytics/` producing schema-v1 `match_report.json` |
| Visualization | 2D tactical radar rendering & video overlay export | `backend/visualization/` (`render_radar_frame`, `compose_radar_overlay`, `build_match_report`) |
| AI Tactical Analyst | Evidence-grounded tactical Markdown & Q&A with Master §18 refusals | `backend/ai/analyst.py` (`generate_tactical_report_markdown`, `answer_question`) |
| Application Layer | SQLite WAL job store, CPU service boundary, FastAPI HTTP server, sequential upload worker | `backend/app/{storage,service,api}.py`, `scripts/{seed_demo_jobs,run_api}.py` |
| Frontend Dashboard | React + TypeScript + Vite + Tailwind tactical workspace | `frontend/` (`frontend/src/api/client.ts` bound to FastAPI routes + local `match_report.json` mode) |

`configs/models.yaml` is the source of model provenance and clearance status; `backend/cv/config.py` owns validation. Upstream references (`E:/PitchVision-References/sports`, `E:/PitchVision-References/PnLCalib`) are isolated and unmodified. Uploaded videos in `backend/app/api.py` are processed sequentially on a single background worker thread (`queue.Queue`) so concurrent GPU runs never OOM on RTX 3050 6 GB.
