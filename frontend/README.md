# PitchVision tactical workspace

Local React + TypeScript + Vite + Tailwind dashboard. No Python process, CV inference or GPU is started by this app.

```powershell
cd E:\PitchVision-AI\frontend
npm install
npm run build
npm run dev
```

Load `outputs/demo_reports/SNGS-060/match_report.json` using **Load local match_report.json**. The browser reads the chosen file locally; no upload occurs. No report is bundled or served publicly. Data is not retained after refresh. Load errors preserve the last valid report and show an explicit error.

The existing demo report is historical role-segmented output with 17 candidate events. The frontend deliberately preserves that report's values and honesty notes; it does not claim that it contains the newer majority-role or physical-gate results. Null values display as `—`, never zero. No statistics are prefilled on the landing screen.

The default pitch is FIFA 105×68 m. A report with other dimensions is rendered at those dimensions and explicitly labeled. Heatmaps are 12×8 sample occupancy. Lines are window medians on a reference axis, not simultaneous formations. Event endpoints come only from supplied supporting coordinates. Network aggregates in `passing_networks` have no edge coordinates, so arrows use actual candidate-event endpoints rather than fabricated network-node positions.

## API contract proposed for the FastAPI wrapper

Set `VITE_API_BASE_URL` in `.env.local` if needed (default `http://127.0.0.1:8000`). API requests are explicit; local-file mode does not call the API. Cross-origin development requires the future backend to allow the frontend origin through CORS.

| Client | Proposed route | Payload/result |
|---|---|---|
| listJobs | GET /api/jobs | AnalysisJobSummary[] |
| getJob | GET /api/jobs/{id} | AnalysisJobSummary |
| getJobReport | GET /api/jobs/{id}/report | MatchReport |
| getJobMarkdown | GET /api/jobs/{id}/markdown?language=vi\|en | plain Markdown text |
| askJobAnalyst | POST /api/jobs/{id}/ask | `{question, language}` → AnalystAnswer |
| getRadarVideoUrl | /api/jobs/{id}/radar-video | browser-playable video |

These are frontend integration contracts, not a claim that HTTP routes already exist. The Python service signatures/schema were inspected read-only. Q&A and Markdown are disabled for local files. The UI never substitutes an invented offline answer. API errors are surfaced, including timeout/network/CORS failure.

Types preserve canonical JSON field names, nullable metrics, role-segment provenance and optional majority-role metadata. The report loader validates canonical sections and nested analytics/shape/event values; it is a client-side schema-shape guard, not independent verification of physical accuracy.

## Browser checks

```powershell
npm test
```

Playwright uses installed Chrome headlessly (`BROWSER_EXECUTABLE` can override its path). It starts a temporary localhost Vite server and shuts it down afterward. Checks load the real local report, select a track/event, toggle layers, verify mobile overflow, reject invalid/null reports, and exercise **mocked** API routes/refusal/error handling. Screenshots are under ignored `test-results/`. No backend is started by these tests.
