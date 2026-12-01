"""CPU demo integration with synthetic video and tracking, not model inference."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.app import JobStore
from scripts.generate_match_demo import generate_demo, main, make_contact_sheet


@pytest.fixture
def inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    video = source / "video.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
    assert writer.isOpened()
    rows = []
    for frame in range(10):
        writer.write(np.full((180, 320, 3), 30+frame*5, np.uint8))
        rows.append(dict(frame_id=frame, timestamp_s=frame/25, calibration=dict(valid=True, status="OK"),
            players=[dict(track_id=7, team_id=0, role="player", pitch_position=[10+frame*.1, 20],
                          position_source="OBSERVED", position_confidence=.9)],
            ball=dict(pitch_position=[10+frame*.1, 20], position_source="OBSERVED")))
    writer.release()
    frames = source / "frames.jsonl"
    frames.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    summary = source / "run_summary.json"
    summary.write_text(json.dumps(dict(pitch_length_m=105, pitch_width_m=68)))
    return video, frames, summary


def decode_count(path):
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    return count


def test_cli_ten_frame_complete_demo(tmp_path, inputs, capsys):
    video, frames, summary = inputs
    output = tmp_path / "demo"
    assert main(["--video", str(video), "--frames-jsonl", str(frames), "--run-summary", str(summary),
                 "--output-dir", str(output)]) == 0
    result = json.loads(capsys.readouterr().out)
    for name in ("match_report.json", "tactical_report_vi.md", "tactical_report_en.md", "qa_samples.json",
                 "radar_overlay.mp4", "radar_contact.jpg", "demo_summary.json", "pitchvision.db"):
        assert (output/name).is_file() and (output/name).stat().st_size > 0
    assert decode_count(output / "radar_overlay.mp4") == 10
    assert result["radar_verification"]["decoded_frames"] == 10
    assert result["radar_verification"]["sampled_frame_ids"] == [0, 2, 4, 5, 7, 9]
    image = cv2.imread(str(output / "radar_contact.jpg"))
    assert image.shape == (772, 1920, 3)
    assert result["source_hashes_before"] == result["source_hashes_after"]
    assert result["inference_executed"] is False and result["qa_expectations_met"]
    qa = json.loads((output / "qa_samples.json").read_text(encoding="utf-8"))
    assert [item["answer"]["supported"] for item in qa] == [True, True, False]
    assert "Master §18" in qa[-1]["answer"]["refusal_reason"]
    job = JobStore(output / "pitchvision.db").get_job(result["job_id"])
    assert job.status == "COMPLETED" and job.frames_processed == 10


def test_skip_video_custom_db_and_honest_no_evidence(tmp_path, inputs):
    video, frames, _ = inputs
    frames.write_text("")
    output = tmp_path / "fast"
    result = generate_demo(video, frames, output, db=output / "custom.sqlite3", skip_video=True)
    assert not result["qa_expectations_met"]
    assert result["outputs"]["radar_video"] is None and not (output / "radar_overlay.mp4").exists()
    assert result["report_frames"] == 0


def test_max_frames_only_limits_export(tmp_path, inputs):
    result = generate_demo(inputs[0], inputs[1], tmp_path / "partial", max_frames=3)
    assert result["report_frames"] == 10 and result["radar_verification"]["decoded_frames"] == 3


def test_output_input_and_database_collisions_rejected(tmp_path, inputs):
    with pytest.raises(ValueError):
        generate_demo(inputs[0], inputs[1], inputs[0].parent)
    with pytest.raises(ValueError):
        generate_demo(inputs[0], inputs[1], tmp_path / "demo", db=inputs[1])
    with pytest.raises(ValueError):
        generate_demo(inputs[0], inputs[1], tmp_path / "demo", db=tmp_path / "demo/match_report.json")
    with pytest.raises(ValueError):
        generate_demo(inputs[0], inputs[1], tmp_path / "demo", max_frames=0)


def test_bad_input_rejected_before_registration_without_model_execution(tmp_path, inputs):
    video, frames, _ = inputs
    frames.write_text("bad json")
    output = tmp_path / "failed"
    with pytest.raises(ValueError):
        generate_demo(video, frames, output, skip_video=True)
    # Adapter rejects invalid source before job registration; no fake job result.
    assert JobStore(output / "pitchvision.db").list_jobs() == []


def test_role_change_adapter_keeps_source_read_only_and_provenance(tmp_path, inputs):
    video, frames, _ = inputs
    rows = [json.loads(line) for line in frames.read_text().splitlines()]
    for row in rows[4:6]:
        row["players"][0]["role"] = "goalkeeper"
    frames.write_text("\n".join(json.dumps(r) for r in rows))
    original = frames.read_bytes()
    output = tmp_path / "roles"
    result = generate_demo(video, frames, output, skip_video=True)
    assert result["role_change_count"] == 2 and frames.read_bytes() == original
    report = json.loads((output / "match_report.json").read_text(encoding="utf-8"))
    mapping = report["summary_meta"]["track_role_mapping"]["segments"]
    assert [(s["source_track_id"], s["role"], s["start_frame"], s["end_frame"]) for s in mapping] == [
        (7, "player", 0, 3), (7, "goalkeeper", 4, 5), (7, "player", 6, 9)]
    assert len({s["analysis_track_id"] for s in mapping}) == 3


def test_contact_missing_video_raises(tmp_path):
    with pytest.raises(RuntimeError):
        make_contact_sheet(tmp_path / "absent.mp4", tmp_path / "sheet.jpg")
