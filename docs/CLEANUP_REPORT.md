# Repository Cleanup & Storage Optimization Report — TASK-P15-15

**TASK ID:** `TASK-P15-15`  
**DATE:** 2026-12-01 (Asia/Bangkok)  
**STATUS:** **PASS**  
**QUARANTINE ROOT:** `E:\PitchVision-Quarantine\p15_15\`  
**RESTORE MANIFEST:** `E:\PitchVision-Quarantine\p15_15\restore_manifest.json`

---

## 1. Storage Summary Table (Exact Measured MB, No Double-Counting)

| Directory | Before (MB) | After (MB) | Deleted (MB) | Quarantined (MB) | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `datasets/` | `4,728.36` | `2,089.80` | `0.00` | `2,638.56` | `broadcast_candidates/*/img1` (`1,944.79 MB`) & `broadcast_demo/` (`1,066.98 MB` minus kept files) moved to quarantine; all `Labels-GameState.json`, `demo/`, `challenge/`, `test_videos/` kept |
| `outputs/` | `2,303.22` | `676.25` | `~5.70` | `~1,621.27` | Temp profiling/benchmark dirs deleted; 15 orphan uploads + 9 orphan job dirs + 6 old intermediate `outputs/` runs quarantined; `pitchvision.db` + all 59 DB paths intact |
| `backend/` | `0.78` | `0.30` | `0.48` | `0.00` | `__pycache__/` removed |
| `tests/` | `0.58` | `0.18` | `0.40` | `0.00` | `__pycache__/` removed |
| `frontend/` | `113.08` | `113.08` | `< 0.10` | `0.00` | `test-results/`, `playwright-report/` cleaned (`node_modules/` & `src/` untouched) |
| `models/` | `1,677.99` | `1,677.99` | `0.00` | `0.00` | Protected Group A |
| `data/` | `995.86` | `995.86` | `0.00` | `0.00` | Protected Group A |
| `.venv/` | `5,319.30` | `5,319.30` | `0.00` | `0.00` | Protected Group A |
| `benchmarks/`, `docs/`, `configs/`, `.git/` | `11.20` | `11.20` | `0.00` | `0.00` | Protected Group A |
| **Total Checked** | **`14.80 GB`** | **`10.63 GB`** | **`6.60 MB`** | **`4,259.86 MB`** | **Total space reclaimed from repo: `~4.17 GB` (`4,266.46 MB`)** |

---

## 2. Deleted Files (Group C — Verified 0 Active References)

- **Caches (`backend/`, `tests/`, `.pytest_cache/`, `frontend/test-results/`, `frontend/playwright-report/`):** 31 cache/temp entries removed (`6.60 MB` total).
- **One-off temporary profiling/benchmark directories in `outputs/`:** `_prof_full`, `_prof_no_ball`, `_prof_no_team`, `_prof_player+cal_only`, `_warm_tmp`, `bench_p15_12`, `bench_p15_12_prof`, `benchmark_detailed_batched_sngs060`, `benchmark_fast_sngs060*`, `unified_p04_pnlcalib_50f`, `unified_p04_pnlcalib_50f_s2`. *(Kept `outputs/preflight` as `scripts/record_baseline.py` references `preflight`.)*

---

## 3. Quarantined Files (Group D + Orphaned Workspace Artifacts)

All **41 quarantined items (`4,259.86 MB`)** were moved outside the repository to `E:\PitchVision-Quarantine\p15_15\` with exact source/destination mappings in `E:\PitchVision-Quarantine\p15_15\restore_manifest.json`:

1. **`orphan_uploads/` & `orphan_jobs/` (`~1,130 MB`):** 15 unreferenced `.mp4` files in `outputs/app_workspace/uploads/` and 9 unreferenced job directories in `outputs/app_workspace/jobs/` not referenced by any row in `outputs/app_workspace/pitchvision.db`.
2. **`broadcast_candidates_img1/` (`~1,944.79 MB`):** Raw `img1/*.jpg` frames under `datasets/broadcast_candidates/*/` (already encoded into H.264 `.mp4` in `datasets/demo/`, `datasets/challenge/`, and `data/`). All `Labels-GameState.json` files were preserved in place.
3. **`broadcast_demo_root/` (`1,066.98 MB`):** `datasets/broadcast_demo/` (only referenced by one-time prep script `scripts/prepare_broadcast.py`; zero runtime/test references).
4. **`old_outputs/` (`~491 MB`):** `outputs/unified_p02`, `outputs/unified_p02_upgraded`, `outputs/unified_p02_v2`, `outputs/unified_p04_v1`, `outputs/broadcast_baseline`, `outputs/team_features` (zero runtime/test/DB references).

### 1-Command Rollback
```powershell
.\.venv\Scripts\python -c "import json, shutil; from pathlib import Path; m = json.loads(Path('E:/PitchVision-Quarantine/p15_15/restore_manifest.json').read_text()); [shutil.move(r['quarantine'], r['source']) for r in m['quarantined'] if Path(r['quarantine']).exists()]"
```

---

## 4. Protected Files (Group A — Untouched)

- `.venv/`, `frontend/node_modules/`, `models/`, `data/`, `datasets/demo/`, `datasets/challenge/`, `datasets/test_videos/`, `datasets/manifest.json`, `datasets/ATTRIBUTION.md`, `outputs/app_workspace/pitchvision.db`, `outputs/unified_p04_pnlcalib/`, `benchmarks/`, `configs/`, `backend/`, `frontend/src/`, `tests/`, `docs/`, `.git/`.

---

## 5. Read-Only Unused Code / Dependency Audit & Remaining Opportunities

- **Python dependencies (`pyproject.toml`):** `umap-learn==0.5.7` is no longer used by `engine == "upgraded"` (`FastTeamClassifier` uses `scikit-learn` PCA+KMeans), **but is still required by `sports.common.team.TeamClassifier` for `--engine baseline`**, so it was **kept**.
- **Datasets (`datasets/soccertrack_v2/` — `866.87 MB`):** Kept intact; can be quarantined in a future pass if SoccerTrack-v2 evaluation is no longer needed.
- **Root `outputs/*.jpg` & `*.log` (`~13.4 MB`):** Minor review screenshots/logs left untouched.

---

## 6. Mandatory Post-Cleanup Regression Verification

| Check | Command / Target | Result |
| :--- | :--- | :--- |
| SQLite DB Path Integrity | `outputs/app_workspace/pitchvision.db` (`analysis_jobs`) | **59/59 paths valid (`0` broken paths)** |
| Backend Pytest Suite | `pytest tests/test_api.py tests/test_ai_analyst.py tests/test_broadcast_dataset.py tests/test_pnlcalib_adapter.py -q -p no:cacheprovider` | **58 passed, 1 skipped, 0 failed** (`3.66 s`) |
| Frontend Build | `cd frontend && npm run build` | **PASS** (`212 ms`, `0` TS errors) |
| Frontend Playwright E2E | `cd frontend && npm test` | **3 passed, 0 failed** (`12.3 s`) |
