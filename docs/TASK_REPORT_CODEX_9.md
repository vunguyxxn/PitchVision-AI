# TASK-P04-06 — SQLite Jobs and CPU Application Service

Date: 2026-12-01 (Asia/Bangkok). Standalone application layer completed.

Created exactly five owned repository files:

- `backend/app/__init__.py`
- `backend/app/storage.py`
- `backend/app/service.py`
- `tests/test_app_service.py`
- `docs/TASK_REPORT_CODEX_9.md`

No other repository files edited; no dependency installation, FastAPI, model/GPU execution, commit or push. Existing visualization and AI interfaces are reused without modifications. Storage uses stdlib only; service uses stdlib, OpenCV CPU video I/O and the existing visualization/AI layers. Their indirect NumPy dependency remains inside existing CPU modules. Shared state/changelog were left untouched under the explicit ownership restriction.

## Storage

`JobStore(db_path)` creates the SQLite schema and enables WAL. Connections have a 10s busy timeout, per-operation transactions and explicit close. UUID job IDs, UTC ISO timestamps and strict JSON config are persisted; fresh store instances read the same jobs. Query values use SQL parameters; updates with absent IDs raise KeyError. Newest-first listing uses creation time plus rowid for deterministic ties.

JobStatus contains QUEUED/RUNNING/COMPLETED/FAILED. AnalysisJob is frozen, with detached JSON config. `update_progress` rejects nonfinite/out-of-range progress, invalid statuses, negative counts and processed>total. Optional counts retain previous values. `mark_completed` sets progress=100 and stores artifacts; `mark_failed` retains error text and stage. The additional `update_artifacts` method attaches output metadata without falsely completing a running job. No delete operation is added because the task's specified CRUD interface does not request deletion. No background scheduler or multi-worker execution lease is implemented.

## Service

- Registration validates existing video/JSONL/optional summary paths and creates a QUEUED/CV_READY job in the caller's output directory or a unique workspace subdirectory. It does not run CV and does not claim analysis completion.
- `generate_report_for_job` calls the existing builder/saver, atomically replaces match_report.json, and persists the cache path. `get_report` returns cached JSON, or generates it on demand; Markdown and grounded Q&A delegate to the existing analyst. Report generation alone attaches a cache without changing job lifecycle status.
- `run_job` accepts a queued job, marks RUNNING/CV, calls the injected synchronous runner with `(Path(video), Path(output))`, attaches validated artifacts, marks RUNNING/REPORT and builds the report before COMPLETED. Any exception is recorded as FAILED and re-raised. A running/completed/failed job is not silently executed again. No CV module/model is imported.
- Runner return contract: dict with optional `frames_jsonl_path`, `run_summary_path`, `frames_processed`, `frames_expected`. Without explicit paths it looks for output/frames.jsonl and optional output/run_summary.json, compatible with existing pipeline output layout. Explicit missing summary paths are errors, not silently discarded. An explicitly None or absent default summary is allowed. Runner metadata counts are validated by storage.
- Radar export reads existing frames and video on CPU, uses summary pitch dimensions (105x68 default), writes mp4v at source FPS/resolution, and renders by original frame index. JSONL must have strictly increasing integer frame IDs and timestamps within half a video frame of frame_id/FPS. Sparse rows generate CAL:MISSING radar frames for absent indices, never stale coordinates. Export ends at the last provided tracking index or max_frames; it does not invent tracking for the rest of a longer video. Missing video frames raise instead of publishing truncated output.
- Encoder output goes to a unique temporary MP4, is closed, decoded completely, and required to have exactly the written nonzero frame count before publication and SQLite update. Input video/JSONL/summary/database and cached report paths are protected from radar overwrite. Resources are released and temporary files removed on failure; completed output is not replaced until validation passes.

This is a synchronous local service, not a FastAPI server, upload boundary, inference worker or production concurrency scheduler. Callers remain responsible for authorization, scheduling and lifecycle coordination when adding those layers.

## CPU verification

Exact command from `E:\PitchVision-AI`:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'; .\.venv\Scripts\python -m pytest tests/test_app_service.py -q -p no:cacheprovider
```

Final output:

```text
...................                                                      [100%]
19 passed in 2.55s
```

0 failures, 0 skipped; <3 seconds. Initial 17 cases passed in 2.64s; two additional artifact/truncation regressions produced the final result above. No failing test run occurred. All test data and video frames are synthetic; runner tests are explicitly injected/mocked CV boundaries, not inference PASS claims.

Tests cover SQLite WAL/persistence/newest ordering, config detachment, status/progress/count validation, parameterized queries, unknown IDs, registered-run report generation/cache/on-demand behavior, vi/en Markdown and supported QA/xG refusal, injected-runner success/default paths and failure persistence/rethrow, explicit missing artifacts, sparse-row frame synchronization, max_frames, protected input paths, bad timestamps, empty JSONL and truncated input video.

The real CPU codec test creates a 320x180, 25 FPS, 10-frame synthetic MP4, exports radar, and decodes **10/10 frames** with VideoCapture. Shape/dtype and overlay differences are checked, source video/JSONL bytes remain unchanged, and the output path is persisted. An isolated import test verifies that torch/ultralytics/transformers/FastAPI are not loaded. Bytecode and pytest cache writes were disabled; temporary tests use tmp_path.

## Interface

```python
from pathlib import Path
from backend.app import JobStore, PitchVisionService

service = PitchVisionService(JobStore(Path("jobs.sqlite3")), Path("workspace"))
job = service.register_existing_cv_run(Path("video.mp4"), Path("frames.jsonl"), Path("run_summary.json"))
report = service.get_report(job.job_id)
markdown = service.get_tactical_markdown(job.job_id, language="vi")
answer = service.ask_analyst(job.job_id, "kiểm soát bóng?")
radar_path = service.export_radar_video(job.job_id)
# For a new queued job, explicitly supply the authorized CV runner:
# completed = service.run_job(new_job.job_id, cv_runner)
```
