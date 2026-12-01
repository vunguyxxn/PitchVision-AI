# Roadmap

| Phase | Scope | State |
|---|---|---|
| 01 | Project Initialization & Roboflow Baseline | DONE (verified 2026-12-01) |
| 02 | Computer Vision Pipeline | DONE (verified 2026-12-01 — 422/422 tests, 5-clip upgraded benchmark PASS) |
| 03 | Player, Ball and Team Tracking | DONE (integrated `team/`, `ball/`, `tracking/`; 82–97% team acc, 0.72–1.19 m ball pitch MAE on demos) |
| 04 | Pitch Mapping and Camera Calibration | DONE (verified 2026-12-01 — `PnLCalib` 0.55–0.83 m cleaned MAE, 94.5–100% coverage on 5/5 clips!) |
| 05 | Benchmark and Reliability | DONE (SoccerNet GSR 3-way GT benchmark + 564/564 tests PASS) |
| 06 | Football Data Engine | DONE (`loader.py` role-flicker norm + `trajectory.py` speed gate/EMA, PASS) |
| 07 | Player Analytics | DONE (`player.py` distance/speed/sprints/heatmap, PASS) |
| 08 | Team Analytics | DONE (`team.py` width/length/compactness/convex hull, PASS) |
| 09 | Tactical and Spatial Analysis | DONE (`tactical.py` Voronoi/lines/passing network, PASS) |
| 10 | Passing and Event Detection | DONE (`events.py` possession + physical-gated PASS/TURNOVER, PASS) |
| 11 | Backend API | DONE (verified 2026-12-01 — FastAPI + SQLite WAL + 5 seeded PnLCalib jobs, 570/570 tests PASS) |
| 12 | Frontend and Video Dashboard | DONE (verified 2026-12-01 — React+TS dashboard + `.mp4` upload & live polling, 4/4 Playwright PASS) |
| 13 | Tactical and Analytics Dashboard | DONE (`FifaPitchSvg`, `OverviewCards`, `TeamComparisonPanel`, `PlayerTable`, `EventTimeline`, `AnalystPanel`, 4/4 Playwright PASS) |
| 14 | AI Football Analyst | DONE (`backend/ai/` evidence-based report & grounded Q&A, 45/45 PASS) |
| 15 | Testing and Deployment | DONE (verified 2026-12-01 — Live E2E, `start_pitchvision.ps1`, Dockerfiles & `docker-compose.yml`, 570/570 pytest PASS) |

Future references only; no installation or code integration in Phase 01:

- https://github.com/SoccerNet/sn-gamestate
- https://github.com/SoccerNet/sn-tracking
- https://github.com/evs-broadcast/BroadTrack
- https://github.com/mguti97/PnLCalib
- https://github.com/andrewRowlinson/mplsoccer
- https://github.com/metrica-sports/sample-data

Each future integration needs a concrete technical need, license review and measured benefit.
