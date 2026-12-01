# TASK-P12-01 — React Tactical Dashboard

Date: 2026-12-01 (Asia/Bangkok). Frontend implementation and production build completed.

## Scope

Only `frontend/**` and this report were created/edited. No Python execution/edits, GPU/model operations, backend changes, root dependency/config changes, Git commit or push. Existing real demo JSON was inspected read-only through Node and loaded into the browser test directly from its source path. No report, media or weights were copied into frontend/public or bundled into the site. No dev server remains running (port 4173 listener check returned no entries after testing).

`frontend/.gitignore` excludes node_modules/, dist/, .vite/, test-results/, playwright-report/ and .env.local. Dependencies are pinned in package.json and the npm-generated package-lock.json. npm install reported zero vulnerabilities.

## Implementation

React/TypeScript/Vite/Tailwind app under frontend/src, with deep slate pitch theme, cyan/magenta team colors, mint evidence accents, responsive layout, accessible form labels/focus states and explicit empty/error states. No external fonts or image assets are required.

- `types/matchReport.ts` preserves canonical report names/nullability for MatchReport, PlayerEntry, TeamShapeAggregate, TeamLinesSummary, VoronoiSummary, PossessionSummary, BallEvent, PassingNetwork, AnalysisJobSummary and AnalystAnswer/EvidenceClaim. It includes historical role-segment provenance and optional newer role-normalization metadata. API types correspond to the SQLite service/analyst contracts inspected in earlier tasks.
- `api/client.ts` implements all six requested client operations plus local schema-shape validation. Default VITE_API_BASE_URL is http://127.0.0.1:8000. Failures include explicit network/CORS/HTTP feedback and timeout. IDs are URL-encoded. Proposed route contract and CORS requirements are documented in frontend/README.md; this task does not claim a running FastAPI service or add routes.
- Local file input reads/validates the selected JSON entirely in browser memory, with a 50 MB limit. No upload or browser persistence occurs. No invented sample stats appear before loading. Invalid loads show an error and retain the last valid report. Null metrics remain em dashes/insufficient evidence rather than zeros.
- `FifaPitchSvg.tsx`: proportional FIFA pitch with 9.15 m center circle, 16.5x40.32 penalty boxes, 5.5x18.32 goal areas and 11 m spots. Report dimensions override 105x68 defaults with an explicit notice. Independent toggles control 12x8 selected-track occupancy, median reference-axis team lines, and candidate event arrows. Arrows have exact supplied endpoints and timestamp/distance tooltips; no missing coordinates or aggregate network-node positions are fabricated. Keyboard and timeline selection highlight events.
- `OverviewCards.tsx`: observation bounds/frame count, exact calibration status breakdown, known-ball rate, controlled-possession shares and geometric Voronoi shares. Denominators and estimated support are labeled. Voronoi is explicitly not velocity Pitch Control.
- `TeamComparisonPanel.tsx`: team 0/1 median width, length, compactness, hull area and valid-frame percentage, with partial-visibility caveat.
- `PlayerTable.tsx`: sortable distance/speed/sprint/sample table, ID search and clickable selected-track heatmap. Null sort values stay last. Track IDs are explicitly not real names.
- `EventTimeline.tsx`: chronological candidate list, PASS/TURNOVER filters, exact window timestamps, track pairs, distance, heuristic support and pitch highlight. It does not convert candidate events to verified actions.
- `AnalystPanel.tsx`: API Q&A, refusal/evidence display, language selection and plain-text tactical Markdown view. Local-file mode explicitly disables API-dependent Q&A/Markdown instead of inventing an offline answer. Mandatory Honesty & Scope Notes render every report.honesty_notes entry verbatim with React text escaping. No HTML injection or external LLM is used.
- App shell provides explicit job connection/selection, optional API video artifact view, local import and report-source labels. Async report loads use request IDs to avoid stale replacement. No API request is made simply by opening the local-file workspace.

## Real schema caveat

The inspected `outputs/demo_reports/SNGS-060/match_report.json` is the historical TASK-P04-07 **role-segmented** report (750 frames, 211 reported segments, 17 candidate events), with the original split-role honesty note. It is not the later majority-role/gated-event report. The UI preserves those actual values/notes rather than silently changing them. Displaying this file does not establish its event accuracy or upgrade its data quality. No full-match statistics, formations, identities or xG are asserted.

## Commands and verification

Environment: Node **v24.21.0**, npm **11.19.0**. Selected package versions verified via npm registry metadata, installed and locked: React/ReactDOM 19.3.1, TypeScript 7.0.2, Vite 8.4.0, Tailwind/@tailwindcss-vite 4.3.5, React plugin 6.3.0; Playwright 1.65.1 for browser verification.

Commands, working directory `E:\PitchVision-AI\frontend`:

```powershell
npm install
npm run build
npm test
```

Install output:

```text
added 46 packages, and audited 53 packages in 24s
10 packages are looking for funding
found 0 vulnerabilities
```

Final build output (exit 0):

```text
> pitchvision-dashboard@0.1.0 build
> tsc --noEmit && vite build

vite v8.4.0 building client environment for production...
transforming...
✓ 23 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                   0.42 kB │ gzip:  0.30 kB
dist/assets/index-Ci543iWS.css   14.69 kB │ gzip:  4.46 kB
dist/assets/index-BdHI_7vM.js   243.64 kB │ gzip: 75.93 kB

✓ built in 200ms
```

**0 TypeScript errors, 0 Vite build errors.**

Final browser checks (installed Chrome, headless):

```text
ok 1 real local report, selected heatmap, event layers and mobile layout
ok 2 invalid local report is rejected, null/empty evidence stays empty
ok 3 API contract, Markdown, evidence refusal and failure feedback
ok 4 API unavailable gives actionable local-file fallback
4 passed (8.1s)
```

First browser run: 3 passed / 1 failed because a test text selector matched both the selected-event caveat and the verbatim scope note. Scoped that selector to the Scope Notes panel; all assertions retained. Subsequent/final runs passed. Harmless NO_COLOR/FORCE_COLOR environment warnings were emitted by the test runner; no runtime page exceptions occurred in the real-file interaction test.

Browser checks exercise the actual local report, track #28 selection/heatmap, team lines, event filtering/highlighting, offline Q&A disablement, exact honesty-note display, malformed/empty/null reports and 390px mobile overflow. API tests are **mocked contract checks**, not real backend connectivity. Screenshots at `frontend/test-results/dashboard-desktop.png` and `dashboard-mobile.png` were inspected visually for layout and clipping. Real report load made no backend calls. The temporary Playwright Vite server shut down automatically; listener check confirmed no server left at port 4173.

To open manually later:

```powershell
cd E:\PitchVision-AI\frontend
npm run dev
```

Choose Load local match_report.json and select the existing demo report. See frontend/README.md and .env.example for future API wiring. No hosting or publication was performed.
