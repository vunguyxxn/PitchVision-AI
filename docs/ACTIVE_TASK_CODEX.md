# ACTIVE TASK (CODEX PARALLEL FRONTEND TRACK #12) — PitchVision AI

**TASK ID:** TASK-P12-01  
**ASSIGNEE:** Codex (Chat B2 — Parallel Frontend Track)  
**PHASE:** Phase 12–13 — Professional Frontend & Tactical Analytics Dashboard (`frontend/`)  
**PRIORITY:** High  
**TITLE:** Build React + TypeScript + Vite + Tailwind Tactical Analytics Dashboard (`frontend/`) Consuming Exact `match_report.json` Schema — Zero Overlap with Chat B1  
**STATUS:** TODO

---

## PARALLEL COORDINATION RULES (STRICT)

Antigravity Chat B1 is finishing `TASK-P04-02` (`PnLCalib` GPU benchmark on `backend/cv/*`, `configs/*`, `docs/TASK_REPORT.md`, `benchmarks/*`, `pyproject.toml`).
1. **100% FRONTEND-ONLY (Node v24 / npm 11, ZERO GPU, ZERO PYTHON EDITS):**
2. **EXCLUSIVE FILE OWNERSHIP (ONLY create/edit files inside `frontend/` + report):**
   - `frontend/**` (include `frontend/.gitignore` excluding `node_modules/` and `dist/`)
   - `docs/TASK_REPORT_CODEX_12.md`
3. **DO NOT TOUCH ANY OTHER FILE** (`backend/*`, `scripts/*`, `tests/*`, `configs/*`, `docs/ACTIVE_TASK.md`, `docs/TASK_REPORT.md`, `benchmarks/*`, `pyproject.toml`, `.gitignore`). Do NOT commit or push.

---

## CONTEXT

Core CV calibration (`PnLCalib` `0.55 m` MAE on `SNGS-060`, `99.87%–100%` coverage on 3/3 completed clips) and the entire backend Data Engine + Analytics + Visualization + AI Analyst + SQLite Service stack (`188/188` CPU tests PASS) are verified.

Read `outputs/demo_reports/SNGS-060/match_report.json` (read-only) to verify the exact real JSON schema produced by `backend/visualization/report_builder.py` so every TypeScript type and component matches 100% verbatim!

## OBJECTIVE

Create a clean, modern, professional **React + TypeScript + Vite + Tailwind CSS** web application under `frontend/`:

1. **Project Setup (`frontend/`):**
   - `package.json`, `tsconfig.json`, `vite.config.ts`, `index.html`, `frontend/.gitignore` (ignoring `node_modules/`, `dist/`, `.vite/`).
   - Clean dark-mode football analytics theme (deep pitch slate + emerald/cyan/magenta team accents, crisp typography, responsive layout).

2. **Strict Schema & API Client (`frontend/src/types/matchReport.ts`, `frontend/src/api/client.ts`):**
   - Exact TypeScript interfaces matching `build_match_report(...)` JSON (`MatchReport`, `PlayerEntry`, `TeamShapeAggregate`, `TeamLinesSummary`, `VoronoiSummary`, `PossessionSummary`, `BallEvent`, `PassingNetwork`, `AnalysisJobSummary`, `AnalystAnswer`).
   - API client ready for Phase 11 FastAPI (`VITE_API_BASE_URL` default `http://127.0.0.1:8000`):
     - `listJobs()`, `getJob(id)`, `getJobReport(id)`, `getJobMarkdown(id, lang)`, `askJobAnalyst(id, question, lang)`, `getRadarVideoUrl(id)`.
   - **Local JSON File Loader:** Allows loading any exported `match_report.json` directly from disk in the browser (via `<input type="file" accept=".json">`) so the dashboard works immediately even before FastAPI is started!

3. **Core Interactive Tactical Dashboard Components (`frontend/src/components/`):**
   - **`FifaPitchSvg.tsx`:** Exact FIFA **105×68 m** interactive SVG pitch supporting toggleable layers:
     - **Player Heatmap (12×8 grid)** for any selected `track_id` (with intensity legend).
     - **Team Lines** (defensive / midfield / attacking X-lines for Team 0 & Team 1, clearly noting `+X` reference axis).
     - **Passing Network / Candidate Events** (directed arrows from `release_position_m` to `reception_position_m` colored by `PASS` vs `TURNOVER`, hover tooltip with timestamp & distance).
   - **`OverviewCards.tsx`:** Observation window (`start_time_s → end_time_s`), calibration status breakdown, known-ball rate, Team 0 vs Team 1 controlled possession bar, Voronoi geometric spatial share bar (explicitly labeled "Geometric Voronoi, not velocity Pitch Control").
   - **`TeamComparisonPanel.tsx`:** Side-by-side Team 0 vs Team 1 table/bars for median `width_m`, `length_m`, `compactness_m`, `convex_hull_area_m2`, and `valid_frame_rate_pct`.
   - **`PlayerTable.tsx`:** Sortable table of observed `track_id`s (distance, max speed, sprints, valid/missing/outlier samples); clicking a row highlights that track's heatmap on `FifaPitchSvg` (explicitly noting `track_id` ≠ real player identity).
   - **`EventTimeline.tsx`:** Chronological list of candidate `PASS` and `TURNOVER` events with `[start_time_s -> end_time_s]`, track pair, distance, and confidence badge; clicking an event highlights it on the pitch!
   - **`AnalystPanel.tsx`:** Interactive Q&A box + Report view wired to FastAPI `/api/jobs/{id}/ask` (and clear honest notice when in local-file offline mode), plus collapsible **Mandatory Honesty & Scope Notes** panel rendering `report.honesty_notes` verbatim (Master §18!).

4. **Verification:**
   - Run `npm install` inside `frontend/`.
   - Run `npm run build` (`tsc --noEmit && vite build`) and confirm **0 TypeScript errors, 0 build errors**.
   - Do NOT leave a dev server daemon running at exit.

## ACCEPTANCE CRITERIA

1. Only files inside `frontend/` and `docs/TASK_REPORT_CODEX_12.md` created; `frontend/.gitignore` excludes `node_modules/` and `dist/`.
2. `npm run build` inside `frontend/` exits `0` with **0 TypeScript errors and 0 Vite build errors**.
3. All components strictly match the real `outputs/demo_reports/SNGS-060/match_report.json` schema and display Master §18 scope/honesty caveats honestly (never claiming formations, xG, or full-match stats).
4. Compact report written to `docs/TASK_REPORT_CODEX_12.md` with exact commands, build output, and component summary.
