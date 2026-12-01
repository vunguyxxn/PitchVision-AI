"""CPU-only FastAPI contract tests for backend/app/api.py."""
import json
from pathlib import Path
import threading
import time

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app.api import create_app


def _write_synthetic_mp4(path: Path, frames: int = 4, fps: float = 25.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90))
    assert writer.isOpened()
    try:
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        frame[:, :] = (40, 90, 40)
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()
    return path


def _write_synthetic_cv_outputs(output_dir: Path, frames: int = 4, fps: float = 25.0) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_path = output_dir / "frames.jsonl"
    summary_path = output_dir / "run_summary.json"
    rows = []
    for idx in range(frames):
        rows.append(
            json.dumps(
                {
                    "frame_id": idx,
                    "timestamp_s": idx / fps,
                    "calibration": {
                        "valid": True,
                        "status": "OK",
                        "homography": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                    },
                    "players": [
                        {
                            "track_id": 1,
                            "role": "player",
                            "team_id": 0,
                            "bbox_xyxy": [20.0 + idx * 2, 30.0, 35.0 + idx * 2, 70.0],
                            "pitch_position": [4000.0 + idx * 50.0, 3000.0],
                            "position_source": "OBSERVED",
                        },
                        {
                            "track_id": 2,
                            "role": "player",
                            "team_id": 1,
                            "bbox_xyxy": [100.0, 30.0, 115.0, 70.0],
                            "pitch_position": [6500.0 - idx * 40.0, 3400.0],
                            "position_source": "OBSERVED",
                        },
                    ],
                    "ball": {
                        "detected": True,
                        "bbox_xyxy": [25.0 + idx * 2, 65.0, 31.0 + idx * 2, 71.0],
                        "pitch_position": [4010.0 + idx * 50.0, 3005.0],
                        "position_source": "OBSERVED",
                    },
                }
            )
        )
    frames_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    summary_path.write_text(
        json.dumps(
            {
                "frames_processed": frames,
                "frames_total": frames,
                "pitch_length_m": 105.0,
                "pitch_width_m": 68.0,
            }
        ),
        encoding="utf-8",
    )
    return frames_path, summary_path


def test_api_health_empty_list_and_404s(tmp_path: Path) -> None:
    app = create_app(tmp_path / "pitchvision.db", tmp_path / "workspace")
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    jobs = client.get("/api/jobs")
    assert jobs.status_code == 200
    assert jobs.json() == []

    missing_id = "non-existent-job"
    assert client.get(f"/api/jobs/{missing_id}").status_code == 404
    assert client.get(f"/api/jobs/{missing_id}/report").status_code == 404
    assert client.get(f"/api/jobs/{missing_id}/markdown?language=vi").status_code == 404
    assert (
        client.post(
            f"/api/jobs/{missing_id}/ask",
            json={"question": "Possession?", "language": "en"},
        ).status_code
        == 404
    )
    assert client.get(f"/api/jobs/{missing_id}/radar-video").status_code == 404
    assert client.get(f"/api/jobs/{missing_id}/source-video").status_code == 404
    assert client.get(f"/api/jobs/{missing_id}/timeline").status_code == 404
    assert client.get(f"/api/jobs/{missing_id}/overlay-frames").status_code == 404


def test_api_registered_job_report_markdown_ask_and_radar_video(tmp_path: Path) -> None:
    app = create_app(tmp_path / "pitchvision.db", tmp_path / "workspace")
    video_path = _write_synthetic_mp4(tmp_path / "inputs" / "clip.mp4")
    frames_path, summary_path = _write_synthetic_cv_outputs(tmp_path / "cv_out")
    job = app.state.service.register_existing_cv_run(
        video_path=video_path,
        frames_jsonl_path=frames_path,
        run_summary_path=summary_path,
        output_dir=tmp_path / "workspace" / "job_out",
    )

    client = TestClient(app)
    listed = client.get("/api/jobs")
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["job_id"] == job.job_id

    fetched = client.get(f"/api/jobs/{job.job_id}")
    assert fetched.status_code == 200
    assert fetched.json()["job_id"] == job.job_id

    report_res = client.get(f"/api/jobs/{job.job_id}/report")
    assert report_res.status_code == 200
    report = report_res.json()
    assert report["schema_version"] == 1
    assert report["pitch_dimensions_m"] == {"length": 105.0, "width": 68.0}
    assert "1" in report["players"]

    md_vi = client.get(f"/api/jobs/{job.job_id}/markdown?language=vi")
    assert md_vi.status_code == 200
    assert md_vi.text.strip()

    md_en = client.get(f"/api/jobs/{job.job_id}/markdown?language=en")
    assert md_en.status_code == 200
    assert md_en.text.strip()

    ask_supported = client.post(
        f"/api/jobs/{job.job_id}/ask",
        json={"question": "What is the calibration quality?", "language": "en"},
    )
    assert ask_supported.status_code == 200
    ans_ok = ask_supported.json()
    assert ans_ok["supported"] is True
    assert ans_ok["refusal_reason"] is None
    assert len(ans_ok["claims"]) > 0

    ask_xg = client.post(
        f"/api/jobs/{job.job_id}/ask",
        json={"question": "What is the expected goals xG for team 0?", "language": "en"},
    )
    assert ask_xg.status_code == 200
    ans_xg = ask_xg.json()
    assert ans_xg["supported"] is False
    assert ans_xg["refusal_reason"]

    radar_res = client.get(f"/api/jobs/{job.job_id}/radar-video")
    assert radar_res.status_code == 200
    assert radar_res.headers["content-type"].startswith("video/mp4")
    assert len(radar_res.content) > 0

    # Second request serves the cached radar_overlay.mp4 in browser-compatible H.264.
    radar_res_cached = client.get(f"/api/jobs/{job.job_id}/radar-video")
    assert radar_res_cached.status_code == 200
    assert len(radar_res_cached.content) == len(radar_res.content)
    from backend.visualization.radar import read_video_fourcc
    cached_path = Path(app.state.store.get_job(job.job_id).radar_video_path)
    assert read_video_fourcc(cached_path) in {"h264", "avc1"}

    # Source video endpoint returns original MP4 bytes.
    source_res = client.get(f"/api/jobs/{job.job_id}/source-video")
    assert source_res.status_code == 200
    assert source_res.headers["content-type"].startswith("video/mp4")
    assert source_res.content == video_path.read_bytes()

    # Timeline endpoint aggregates frames.jsonl into chronological buckets.
    tl_res = client.get(f"/api/jobs/{job.job_id}/timeline")
    assert tl_res.status_code == 200
    tl = tl_res.json()
    assert tl["job_id"] == job.job_id
    assert tl["total_frames"] == 4
    assert len(tl["buckets"]) == 4
    for bucket in tl["buckets"]:
        assert 0.0 <= bucket["player_ratio"] <= 1.0
        assert 0.0 <= bucket["ball_ratio"] <= 1.0
        assert 0.0 <= bucket["cal_ok_ratio"] <= 1.0
        assert bucket["player_ratio"] == 1.0
        assert bucket["cal_ok_ratio"] == 1.0

    # Overlay frames endpoint returns compact per-frame feet & pitch coordinates.
    ov_res = client.get(f"/api/jobs/{job.job_id}/overlay-frames")
    assert ov_res.status_code == 200
    ov = ov_res.json()
    assert ov["job_id"] == job.job_id
    assert ov["width"] == 160
    assert ov["height"] == 90
    assert len(ov["frames"]) == 4
    first_frame = ov["frames"][0]
    assert len(first_frame["p"]) == 2
    assert first_frame["p"][0][0] == 1
    assert first_frame["p"][0][1] == 0
    assert first_frame["b"] is not None
    assert len(first_frame["b"]) == 4


def test_api_upload_replaces_active_job_and_rejects_non_mp4(tmp_path: Path) -> None:
    started = threading.Event()

    def mock_cv_runner(video_path: Path, output_dir: Path) -> dict:
        if "match1" in video_path.name:
            started.set()
            time.sleep(0.2)
        frames_path, summary_path = _write_synthetic_cv_outputs(output_dir)
        return {
            "frames_jsonl_path": frames_path,
            "run_summary_path": summary_path,
            "frames_processed": 4,
            "frames_expected": 4,
        }

    app = create_app(tmp_path / "pitchvision.db", tmp_path / "workspace", cv_runner=mock_cv_runner)
    client = TestClient(app)

    bad = client.post(
        "/api/jobs/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert bad.status_code == 400

    sample_mp4 = _write_synthetic_mp4(tmp_path / "sample.mp4")
    mp4_bytes = sample_mp4.read_bytes()

    up1 = client.post(
        "/api/jobs/upload",
        files={"file": ("match1.mp4", mp4_bytes, "video/mp4")},
    )
    assert up1.status_code == 201
    assert up1.json()["status"] == "RUNNING"
    started.wait(timeout=2.0)

    up2 = client.post(
        "/api/jobs/upload",
        files={"file": ("match2.mp4", mp4_bytes, "video/mp4")},
    )
    assert up2.status_code == 201
    id1, id2 = up1.json()["job_id"], up2.json()["job_id"]

    # First interrupted job was removed immediately; second runs to completion.
    assert client.get(f"/api/jobs/{id1}").status_code == 404

    deadline = time.time() + 10.0
    while time.time() < deadline:
        j2 = client.get(f"/api/jobs/{id2}").json()
        if j2["status"] == "COMPLETED":
            break
        time.sleep(0.05)

    assert client.get(f"/api/jobs/{id2}").json()["status"] == "COMPLETED"
    rep2 = client.get(f"/api/jobs/{id2}/report")
    assert rep2.status_code == 200
    assert rep2.json()["schema_version"] == 1


def test_api_startup_cleans_stale_jobs_and_delete_endpoint(tmp_path: Path) -> None:
    from backend.app.storage import JobStore

    db_path = tmp_path / "pitchvision.db"
    ws_dir = tmp_path / "workspace"
    store = JobStore(db_path)
    video_path = _write_synthetic_mp4(tmp_path / "inputs" / "clip.mp4")
    frames_path, summary_path = _write_synthetic_cv_outputs(tmp_path / "cv_out")

    stale_queued = store.create_job(video_path, ws_dir / "q")
    stale_running = store.create_job(video_path, ws_dir / "r")
    store.update_progress(stale_running.job_id, "RUNNING", 30.0, "CV")
    completed = store.create_job(video_path, ws_dir / "c")
    store.mark_completed(completed.job_id, frames_path, summary_path)

    app = create_app(db_path, ws_dir)
    client = TestClient(app)

    jobs = client.get("/api/jobs").json()
    assert [j["job_id"] for j in jobs] == [completed.job_id]
    assert client.get(f"/api/jobs/{stale_queued.job_id}").status_code == 404
    assert client.get(f"/api/jobs/{stale_running.job_id}").status_code == 404

    deleted = client.delete(f"/api/jobs/{completed.job_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "job_id": completed.job_id}
    assert client.get(f"/api/jobs/{completed.job_id}").status_code == 404
    assert client.delete(f"/api/jobs/{completed.job_id}").status_code == 404


@pytest.mark.parametrize(
    "origin",
    [
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
    ],
)
def test_api_cors_allows_expected_frontend_origins(tmp_path: Path, origin: str) -> None:
    app = create_app(tmp_path / "pitchvision.db", tmp_path / "workspace")
    client = TestClient(app)

    res = client.get("/api/health", headers={"Origin": origin})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == origin

    disallowed = client.get("/api/health", headers={"Origin": "http://evil.example.com"})
    assert disallowed.status_code == 200
    assert "access-control-allow-origin" not in disallowed.headers
