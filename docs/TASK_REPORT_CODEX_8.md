# TASK-P04-05 — Deterministic Evidence Analyst

Date: 2026-12-01 (Asia/Bangkok). Standalone stdlib-only implementation completed.

Created exactly five owned repository files:

- `backend/ai/__init__.py`
- `backend/ai/evidence.py`
- `backend/ai/analyst.py`
- `tests/test_ai_analyst.py`
- `docs/TASK_REPORT_CODEX_8.md`

No edits to other files, no dependencies, no LLM SDK/network/model/media loading, no GPU work and no commit/push. Shared state/changelog were left untouched under the explicit ownership restriction. Runtime imports use only Python stdlib and this package's own modules; importing visualization/analytics/data-engine is unnecessary because input is their already-built report dict.

## Evidence and output

`extract_evidence_claims` returns frozen EvidenceClaim records in six categories, with copied exact report values, relevant window/event timestamps, confidence and limitations. Missing/null metrics and zero-valid-frame spatial categories are skipped; real measured zeros remain zeros. Input reports are not modified and claims do not alias mutable report metrics.

- Data quality: observation frame count, window and exact calibration status breakdown. Status acceptance is not ground-truth accuracy.
- Possession: extracted only with controlled_frames>0, with controlled shares and available ball coverage/counts. This is proximity possession over the observed window.
- Team shape: separate per-team median width/length/compactness/hull area with valid frames/coverage, allowing direct evidence comparison without claiming formations.
- Spatial: geometric Voronoi shares and separate reference-axis line medians; explicitly not velocity-based Pitch Control. +X is a reference, not an inferred real attack direction.
- Workload: top five tracks by supplied window distance, deterministic tie ordering, exact speed/sprint/sample metrics where present. Track ID is not real identity. Explicit queries for tracks outside the extracted set return insufficient evidence rather than substituting another track.
- Candidate events: exact PASS/TURNOVER frame/time bounds, tracks/teams, nullable distance, input heuristic confidence, and supporting coordinates when supplied. No verified-touch claim.

Confidence describes support, never correctness probability: HIGH requires >=30 support samples and reported coverage >=90%; MEDIUM requires >=3 samples with absent coverage or coverage >=50%; otherwise LOW. Unknown coverage never yields HIGH. Events have no support-count field in this report schema, so their evidence grade is LOW; their original numeric confidence is preserved separately in metrics. Workload/quality without an explicit coverage field are conservatively capped at MEDIUM. No made-up coverage or calibration accuracy is introduced.

`generate_tactical_report_markdown` supports vi/en headings, factual metric labels, exact JSON metric values and `[t1 -> t2 s]` bounds, plus mandatory scope/limits. Field names remain the report's canonical identifiers. Vietnamese reports localize presentation/scope while retaining source limitations verbatim in their original language. Confidence thresholds and metric values are deterministic; no LLM-generated explanation or unsupported tactical recommendation is involved.

`answer_question` runs an accent/case-normalized unsupported-topic guard first, including mixed queries. xG/xA, expected goals/assists, offside/việt vị, formations (4-3-3/4-4-2/3-5-2), referee decisions/cards/penalty decisions, full-match totals and real identities are refused with a Master §18 reason. Generic observed team-shape questions remain supported; named formations are refused. Vietnamese 'bao xa' (how far) is distinguished from xA.

Supported routing selects matching EvidenceClaims only, with optional track/team filtering and metric-specific checks for speed/sprint/width/length/compactness/Voronoi/PASS/TURNOVER. Missing requested evidence returns supported=False with no claims. Answers display exact supporting metrics and explicit limits, without inferring missing values. Routing is a finite deterministic keyword interface, not general natural-language understanding; unknown phrasing can return insufficient matching evidence.

## CPU tests

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_ai_analyst.py -q -p no:cacheprovider
```

Final output:

```text
.............................................                            [100%]
45 passed in 0.33s
```

0 failures, 0 skipped; <2 s. All fixtures are synthetic report dictionaries matching build_match_report's schema; no inference/real-match accuracy claim. Tests cover six categories, exact unrounded values/timestamps, vi/en Markdown, supported routes, prohibited topics/mixed questions, empty/null evidence, entity/metric filtering, true zero values, nullable event distances, deterministic outputs, support grades and report immutability. AST import checks and a fresh `python -S -B` subprocess establish stdlib-only imports with site-packages unavailable.

Initial run: 43 passed, 1 failed because Vietnamese 'bao xa' was caught as xA. Corrected the guard, then 44 passed in 0.27s. Added zero/null regression coverage and metric-specific routing; final 45 passed result above. No assertions were removed to obtain PASS.

## Interface

```python
from backend.ai import extract_evidence_claims, generate_tactical_report_markdown, answer_question

claims = extract_evidence_claims(report)
markdown_vi = generate_tactical_report_markdown(report, language="vi")
answer = answer_question(report, "Track 7 chạy bao xa?", language="vi")
# Inspect answer.supported / answer.claims / answer.refusal_reason before display.
```

This task adds no API/frontend integration, external LLM or real player identification.
