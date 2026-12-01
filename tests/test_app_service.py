"""CPU application tests with synthetic artifacts; no inference/model loading."""
import json
from dataclasses import FrozenInstanceError
from pathlib import Path
import sqlite3
import subprocess
import sys

import cv2
import numpy as np
import pytest

from backend.app import JobStore, JobStatus, PitchVisionService


@pytest.fixture
def artifacts(tmp_path):
    video = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    assert writer.isOpened()
    rows = []
    for f in range(10):
        writer.write(np.full((180, 320, 3), 25 + f*5, np.uint8))
        rows.append(dict(frame_id=f, timestamp_s=f/25, calibration=dict(valid=True, status="OK"),
            players=[dict(track_id=1, role="player", team_id=0, pitch_position=[10+f*.04, 20],
                          position_source="OBSERVED", position_confidence=.9)],
            ball=dict(pitch_position=[10+f*.04, 20], position_source="OBSERVED", detected=True)))
    writer.release()
    frames = tmp_path / "frames.jsonl"
    frames.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    summary = tmp_path / "run_summary.json"
    summary.write_text(json.dumps(dict(frames_processed=10, frames_expected=10, pitch_length_m=105, pitch_width_m=68)))
    return video, frames, summary


@pytest.fixture
def service(tmp_path):
    return PitchVisionService(JobStore(tmp_path / "jobs.sqlite3"), tmp_path / "workspace")


def test_store_crud_wal_persistence_and_detached_config(tmp_path):
    path = tmp_path / "db.sqlite3"
    store = JobStore(path)
    config = {"test": [1]}
    a = store.create_job(tmp_path / "a.mp4", tmp_path / "a", config)
    b = store.create_job(tmp_path / "b.mp4", tmp_path / "b")
    assert a.status == JobStatus.QUEUED and a.progress_pct == 0
    assert a.job_id != b.job_id and [j.job_id for j in store.list_jobs()] == [b.job_id, a.job_id]
    assert len(store.list_jobs(1)) == 1 and store.list_jobs(0) == []
    config["test"].append(2)
    assert JobStore(path).get_job(a.job_id).config == {"test": [1]}
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert store.get_job("missing") is None
    with pytest.raises(FrozenInstanceError):
        a.status = "FAILED"
    updated = store.update_progress(a.job_id, "RUNNING", 50, "CV", 5, 10)
    assert updated.frames_processed == 5 and updated.frames_total == 10 and updated.updated_at >= a.updated_at
    done = store.mark_completed(a.job_id, tmp_path / "frames.jsonl", report_json_path=tmp_path / "report.json")
    assert done.status == "COMPLETED" and done.progress_pct == 100 and done.report_json_path
    failed = store.mark_failed(b.job_id, "test failure")
    assert failed.status == "FAILED" and failed.error_message == "test failure"


@pytest.mark.parametrize("progress", [-1, 101, float("nan"), float("inf"), True])
def test_invalid_progress_is_atomic(tmp_path, progress):
    store = JobStore(tmp_path / "db.sqlite3")
    job = store.create_job("input.mp4", tmp_path)
    with pytest.raises(ValueError):
        store.update_progress(job.job_id, "RUNNING", progress, "CV")
    assert store.get_job(job.job_id) == job


def test_store_invalid_status_counts_missing_ids_and_sql_parameters(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    job = store.create_job("input.mp4", tmp_path)
    for call in (lambda: store.update_progress(job.job_id, "BOGUS", 0, "CV"),
                 lambda: store.update_progress(job.job_id, "RUNNING", 10, "CV", 11, 10),
                 lambda: store.update_progress(job.job_id, "RUNNING", 10, "CV", -1),
                 lambda: store.list_jobs(-1)):
        with pytest.raises(ValueError):
            call()
    for call in (lambda: store.update_progress("absent", "RUNNING", 0, "CV"),
                 lambda: store.mark_completed("absent", "a"), lambda: store.mark_failed("absent", "bad")):
        with pytest.raises(KeyError):
            call()
    assert store.get_job("' OR 1=1 --") is None and len(store.list_jobs()) == 1


def test_service_registration_report_cache_markdown_and_qa(service, artifacts, monkeypatch):
    video, frames, summary = artifacts
    job = service.register_existing_cv_run(video, frames, summary)
    assert job.current_stage == "CV_READY" and job.frames_jsonl_path == str(frames.resolve())
    report = service.generate_report_for_job(job.job_id)
    assert report["summary_meta"]["frame_count"] == 10
    assert service.store.get_job(job.job_id).report_json_path
    monkeypatch.setattr(service, "generate_report_for_job", lambda _: pytest.fail("must use cached report"))
    assert service.get_report(job.job_id) == report
    assert "Báo cáo" in service.get_tactical_markdown(job.job_id, "vi")
    assert "Evidence-Based" in service.get_tactical_markdown(job.job_id, "en")
    assert service.ask_analyst(job.job_id, "kiểm soát bóng").supported
    assert not service.ask_analyst(job.job_id, "xG?").supported


def decode(path):
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, image = capture.read()
            if not ok:
                break
            frames.append(image)
    finally:
        capture.release()
    return frames


def test_real_cpu_radar_mp4_decodes_ten_frames_and_preserves_sources(service, artifacts):
    video, frames, summary = artifacts
    original_bytes = video.read_bytes(), frames.read_bytes()
    job = service.register_existing_cv_run(video, frames, summary)
    output = service.export_radar_video(job.job_id)
    images = decode(output)
    assert len(images) == 10 and all(image.shape == (180, 320, 3) for image in images)
    assert len(decode(video)) == 10
    assert np.mean(np.abs(images[0].astype(float) - decode(video)[0])) > 1
    assert (video.read_bytes(), frames.read_bytes()) == original_bytes
    assert service.store.get_job(job.job_id).radar_video_path == str(output)


def test_max_frames_and_sparse_tracking_sync_missing_badge(service, artifacts, monkeypatch):
    import backend.app.service as module
    video, frames, _ = artifacts
    rows = [json.loads(line) for line in frames.read_text().splitlines()]
    frames.write_text("\n".join(json.dumps(rows[i]) for i in (0, 3, 9)))
    rendered = []
    original = module.render_radar_frame

    def record(row, config):
        rendered.append(row)
        return original(row, config)

    monkeypatch.setattr(module, "render_radar_frame", record)
    job = service.register_existing_cv_run(video, frames)
    output = service.export_radar_video(job.job_id, max_frames=5)
    assert len(decode(output)) == 5
    assert [i for i, row in enumerate(rendered) if row["calibration"]["valid"]] == [0, 3]
    assert rendered[1]["players"] == []


def test_run_job_injected_runner_success_and_status_flow(service, artifacts):
    video, frames, summary = artifacts
    job = service.store.create_job(video, service.workspace_dir / "run")
    calls = []

    def runner(video_arg, output_arg):
        calls.append((video_arg, output_arg, service.store.get_job(job.job_id).status))
        return dict(frames_jsonl_path=str(frames), run_summary_path=str(summary), frames_processed=10, frames_expected=10)

    done = service.run_job(job.job_id, runner)
    assert calls == [(video, Path(job.output_dir), "RUNNING")]
    assert done.status == "COMPLETED" and done.frames_processed == done.frames_total == 10
    assert done.report_json_path and done.progress_pct == 100
    with pytest.raises(ValueError):
        service.run_job(job.job_id, runner)


def test_runner_default_artifact_paths(service, artifacts):
    video, frames, summary = artifacts
    job = service.store.create_job(video, service.workspace_dir / "default")

    def runner(video, output):
        (output / "frames.jsonl").write_bytes(frames.read_bytes())
        (output / "run_summary.json").write_bytes(summary.read_bytes())
        return dict(frames_processed=10, frames_expected=10)

    assert service.run_job(job.job_id, runner).status == "COMPLETED"


def test_runner_exception_and_report_failure_persist_and_reraise(service, artifacts):
    video, _, _ = artifacts
    job = service.store.create_job(video, service.workspace_dir / "failed")

    def failing(video, output):
        raise RuntimeError("injected CV failure")

    with pytest.raises(RuntimeError, match="injected CV failure"):
        service.run_job(job.job_id, failing)
    assert service.store.get_job(job.job_id).error_message == "injected CV failure"
    second = service.store.create_job(video, service.workspace_dir / "badreport")

    def invalid(video, output):
        (output / "frames.jsonl").write_text("broken JSON")
        return {}

    with pytest.raises(ValueError):
        service.run_job(second.job_id, invalid)
    assert service.store.get_job(second.job_id).status == "FAILED"


def test_missing_artifacts_job_and_no_rerun_on_demand(service, artifacts):
    with pytest.raises(KeyError):
        service.get_report("missing")
    with pytest.raises(FileNotFoundError):
        service.register_existing_cv_run(Path("absent.mp4"), artifacts[1])
    job = service.store.create_job(artifacts[0], service.workspace_dir / "no_cv")
    with pytest.raises(ValueError):
        service.get_report(job.job_id)
    ready = service.register_existing_cv_run(*artifacts)
    assert service.get_report(ready.job_id)["summary_meta"]["frame_count"] == 10


def test_radar_errors_dont_update_db_or_leave_partial_output(service, artifacts):
    video, frames, summary = artifacts
    job = service.register_existing_cv_run(video, frames, summary)
    for output in (video, frames, service.store.db_path):
        with pytest.raises(ValueError):
            service.export_radar_video(job.job_id, output)
    with pytest.raises(ValueError):
        service.export_radar_video(job.job_id, max_frames=0)
    rows = [json.loads(line) for line in frames.read_text().splitlines()]
    rows[2]["timestamp_s"] = 99
    frames.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="timestamp"):
        service.export_radar_video(job.job_id)
    assert service.store.get_job(job.job_id).radar_video_path is None
    assert not list(Path(job.output_dir).glob("*.mp4"))


def test_empty_tracking_radar_fails_honestly(service, artifacts):
    video, frames, _ = artifacts
    frames.write_text("")
    job = service.register_existing_cv_run(video, frames)
    with pytest.raises(ValueError, match="no tracking frames"):
        service.export_radar_video(job.job_id)


def test_video_ends_before_tracking_does_not_publish_partial_mp4(service, artifacts):
    video, frames, _ = artifacts
    rows = [json.loads(line) for line in frames.read_text().splitlines()]
    extra = dict(rows[-1], frame_id=10, timestamp_s=.4)
    frames.write_text("\n".join(json.dumps(r) for r in rows + [extra]))
    job = service.register_existing_cv_run(video, frames)
    with pytest.raises(RuntimeError, match="video ended"):
        service.export_radar_video(job.job_id)
    assert service.store.get_job(job.job_id).radar_video_path is None
    assert not list(Path(job.output_dir).glob("*.mp4"))


def test_explicit_missing_runner_summary_is_failed_not_silently_dropped(service, artifacts):
    video, frames, _ = artifacts
    job = service.store.create_job(video, service.workspace_dir / "missing_summary")
    with pytest.raises(FileNotFoundError):
        service.run_job(job.job_id, lambda v, o: dict(frames_jsonl_path=frames,
                                                    run_summary_path=o / "missing.json"))
    assert service.store.get_job(job.job_id).status == "FAILED"


def test_fresh_import_no_inference_or_web_framework():
    code = ("import sys; import backend.app; "
            "assert not ({'torch','ultralytics','transformers','fastapi'} & set(sys.modules))")
    result = subprocess.run([sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
