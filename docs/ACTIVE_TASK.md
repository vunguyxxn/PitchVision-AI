# ACTIVE TASK — PitchVision AI (SAFE PROJECT CLEANUP & STORAGE OPTIMIZATION)

**TASK ID:** TASK-P15-15  
**ASSIGNEE:** Antigravity Chat B1  
**PHASE:** Phase 15 Safe Maintenance & Cleanup  
**PRIORITY:** Medium-High  
**TITLE:** Execute Safe, Reversible Repository Cleanup (Eliminate Verified Caches, Temp Benchmark Runs, Orphaned Upload Artifacts & Duplicate Raw Frames) with Zero Functional Regression  
**STATUS:** DONE — PASS (Verified by Chat A)

---

## ABSOLUTE SAFETY RULES (PRIORITY ORDER: STABILITY > DATA INTEGRITY > ACCURACY > STORAGE)

1. **NEVER touch `GROUP A — PROTECTED`:**
   - `.venv/` (`5,319 MB`), `frontend/node_modules/`, `models/` (`1,678 MB` — all 5 active weights), `data/` (`996 MB` — user's 11 `.mp4` demo clips), `datasets/demo/`, `datasets/challenge/`, `datasets/test_videos/`, `datasets/manifest.json`, `datasets/ATTRIBUTION.md`, `outputs/app_workspace/pitchvision.db` + **every file path referenced by any row in `pitchvision.db`**, `outputs/unified_p04_pnlcalib/`, `benchmarks/`, `configs/`, `backend/`, `frontend/src/`, `tests/`, `docs/`, `.git/`.
2. **NEVER run destructive Git commands** (`git reset --hard`, `git clean -fdx`, history rewrites, commits, or pushes).
3. **NEVER alter CV algorithms, thresholds, API contracts, database schema, or frontend Luxury UI.**
4. **When in doubt: KEEP and report in `Remaining Opportunities`.**
5. **Quarantine rule for Group D (medium-risk / large recoverable folders):** Do NOT permanently delete Group D folders without user confirmation — either **move them to `E:\PitchVision-Quarantine\p15_15\` with a JSON restore manifest** OR keep them and report exact MB savings + dependency proof!

---

## OBJECTIVE (PRE-AUDITED BY CHAT A — ~15.15 GB INITIAL SIZE)

### Step 1 — Baseline & Pre-Cleanup Snapshot
1. Record initial sizes of top-level folders (`datasets/`, `outputs/`, `frontend/`, total repo size) and verify baseline health:
   - `.\.venv\Scripts\python -m pytest tests/test_api.py tests/test_ai_analyst.py tests/test_broadcast_dataset.py -q -p no:cacheprovider`
   - `cd frontend && npm run build`

### Step 2 — Group C (`SAFE TO CLEAN` — Auto-Clean After Reference Check)
Verify zero active references, then safely delete:
1. **Python & Playwright caches:** all `__pycache__/`, `*.pyc`, `.pytest_cache/`, `frontend/test-results/`, `frontend/playwright-report/`.
2. **One-off temporary profiling/benchmark output folders in `outputs/`** (verify zero references in `tests/`, `scripts/`, `backend/`, `pitchvision.db`):
   - `outputs/_prof_*`, `outputs/_warm_tmp`, `outputs/bench_p15_12*`, `outputs/benchmark_fast_sngs060*`, `outputs/benchmark_detailed_batched_sngs060`, `outputs/unified_p04_pnlcalib_50f*`, `outputs/preflight`.
3. **Orphaned upload files in `outputs/app_workspace/uploads/`:**
   - Query `SELECT job_id, video_path, output_dir, report_path, radar_video_path FROM jobs` (check actual schema first!) in `outputs/app_workspace/pitchvision.db`.
   - Identify files in `outputs/app_workspace/uploads/` NOT referenced by ANY row in `pitchvision.db` (and verify not referenced by any script/test).
   - Move orphaned upload files to `E:\PitchVision-Quarantine\p15_15\orphan_uploads\` (with restore manifest) OR delete if confirmed pure orphaned scratch files from canceled runs.

### Step 3 — Group D (`POTENTIALLY UNUSED` — Verify References & Quarantine Outside Repo, Do NOT Permanently Delete Yet)
Check every reference across `backend/`, `frontend/`, `scripts/`, `tests/`, `configs/`, `datasets/manifest.json`, `pitchvision.db`:
1. **`datasets/broadcast_candidates/*/img1/*.jpg` (~`1,945 MB`):** Raw JPEGs already encoded into H.264 `.mp4` in `datasets/demo/`, `datasets/challenge/`, and `data/`. Keep all `Labels-GameState.json` files! If zero active tests/scripts require `img1/*.jpg`, move `img1/` folders to `E:\PitchVision-Quarantine\p15_15\broadcast_candidates_img1\` with a `restore_manifest.json`.
2. **`datasets/broadcast_demo/` (~`1,067 MB`):** Check if any test/script/DB still references `datasets/broadcast_demo/` (since `SNGS-060/078/097` live in `datasets/demo/` and `SNGS-170.mp4` lives in `data/`). If zero references exist, move to `E:\PitchVision-Quarantine\p15_15\broadcast_demo\` with restore manifest; otherwise KEEP and report.
3. **Old intermediate `outputs/` runs** (`outputs/unified_p02`, `outputs/unified_p02_upgraded`, `outputs/unified_p02_v2`, `outputs/unified_p04_v1`, `outputs/broadcast_baseline`, `outputs/team_features`): Check references in `tests/`, `scripts/`, `benchmarks/`, `docs/`; ONLY quarantine those with zero active runtime/test dependencies, and KEEP any referenced by tests!
4. **Unused code & dependency audit (READ-ONLY REPORT):**
   - Check `backend/`, `frontend/src/`, `scripts/`, `pyproject.toml`, `frontend/package.json` for genuinely unused files/dependencies. Report findings in `docs/CLEANUP_REPORT.md` — do NOT remove packages or refactor code unless 100% verified unused and zero-risk.

### Step 4 — `.gitignore` Hygiene Check
- Review `.gitignore` to ensure temporary profiling outputs (`outputs/_prof_*`, `frontend/test-results/`, `frontend/playwright-report/`, `data/*.mp4`) stay cleanly ignored without hiding any tracked source/config files.

### Step 5 — Mandatory Regression Testing (MUST PASS 100%)
Run after cleanup:
1. `.\.venv\Scripts\python -m pytest tests/test_api.py tests/test_ai_analyst.py tests/test_broadcast_dataset.py tests/test_pnlcalib_adapter.py -q -p no:cacheprovider` → **100% PASS**.
2. `cd frontend && npm run build && npm test` → **0 TS errors, 100% Playwright PASS**.
3. Verify `outputs/app_workspace/pitchvision.db` seeded jobs still resolve every `video_path` & `report_path` on disk (`0` broken paths!).
4. If ANY test fails, immediately restore from `E:\PitchVision-Quarantine\p15_15\restore_manifest.json`!

### Step 6 — Final Report (`docs/CLEANUP_REPORT.md`)
Write a concise, factual `docs/CLEANUP_REPORT.md` with:
- **Storage Summary Table** (Before vs After vs Freed vs Quarantined — exact measured MB, no double-counting!).
- **Deleted Files (Group C)**, **Quarantined Files (Group D) + 1-command Rollback Instructions**, **Protected Files (Group A)**, **Unused Code/Dependency Findings**, and **Regression Test Table (PASS/FAIL)**.
- Update `docs/TASK_REPORT.md` and `docs/CHANGELOG.md`. Do NOT leave background servers running; do NOT commit/push Git.
