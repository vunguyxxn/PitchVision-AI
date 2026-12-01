"""Tests for the unified single-pass structured CV pipeline.

Mocked unit tests are strictly separated from real inference tests (@pytest.mark.inference).
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import supervision as sv

from backend.cv.pipeline.exporter import JsonlFrameExporter
from backend.cv.pipeline.schema import (
    BallRecord,
    CalibrationRecord,
    CalibrationStatus,
    FrameRecord,
    PlayerRecord,
    PositionSource,
)
from backend.cv.pipeline.unified import (
    PLAYER_CLASS_ID,
    PipelineStages,
    UnifiedCVPipeline,
    main as unified_main,
    safe_upstream_calibrate,
    build_upgraded_stages,
)


# ---------------------------------------------------------------------------
# Mocked / CPU unit tests (no model weights required)
# ---------------------------------------------------------------------------


def test_schema_enforces_missing_when_calibration_invalid():
    cal = CalibrationRecord(valid=False, status=CalibrationStatus.INSUFFICIENT_KEYPOINTS.value, num_keypoints=2)
    player = PlayerRecord(
        track_id=1,
        class_id=PLAYER_CLASS_ID,
        role="player",
        team_id=0,
        bbox_xyxy=[10.0, 20.0, 50.0, 120.0],
        pixel_position=[30.0, 120.0],
        pitch_position=None,
        detection_confidence=0.9,
        calibration_valid=False,
        position_source=PositionSource.MISSING.value,
        position_confidence=None,
    )
    rec = FrameRecord(frame_id=0, timestamp_s=0.0, calibration=cal, players=[player])
    data = rec.to_dict()
    assert data["calibration"]["valid"] is False
    assert data["players"][0]["pitch_position"] is None
    assert data["players"][0]["position_source"] == "MISSING"

    with pytest.raises(ValueError, match="pitch_position=None"):
        PlayerRecord(
            track_id=1,
            class_id=PLAYER_CLASS_ID,
            role="player",
            team_id=0,
            bbox_xyxy=[0, 0, 10, 10],
            pixel_position=[5, 10],
            pitch_position=[50.0, 35.0],
            detection_confidence=0.9,
            calibration_valid=False,
            position_source=PositionSource.MISSING.value,
        )

    with pytest.raises(ValueError, match="position_source='MISSING'"):
        PlayerRecord(
            track_id=1,
            class_id=PLAYER_CLASS_ID,
            role="player",
            team_id=0,
            bbox_xyxy=[0, 0, 10, 10],
            pixel_position=[5, 10],
            pitch_position=None,
            detection_confidence=0.9,
            calibration_valid=False,
            position_source=PositionSource.OBSERVED.value,
        )


def test_safe_upstream_calibrate_handles_few_keypoints_and_singular_geometry():
    pitch_vertices = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], dtype=np.float32)

    # Fewer than 4 valid keypoints -> no crash, INSUFFICIENT_KEYPOINTS
    kps_few = np.array([[10, 10], [20, 20], [0, 0], [0, 0]], dtype=np.float32)
    cal, vt = safe_upstream_calibrate(kps_few, pitch_vertices)
    assert cal.valid is False
    assert cal.status == CalibrationStatus.INSUFFICIENT_KEYPOINTS.value
    assert cal.num_keypoints == 2
    assert cal.homography is None
    assert vt is None

    # All 4 source points collinear / identical -> singular homography guarded cleanly
    kps_singular = np.array([[10, 10], [10, 10], [10, 10], [10, 10]], dtype=np.float32)
    cal_s, vt_s = safe_upstream_calibrate(kps_singular, pitch_vertices)
    assert cal_s.valid is False
    assert cal_s.status in (CalibrationStatus.SOLVER_FAILED.value, CalibrationStatus.NON_FINITE.value)
    assert vt_s is None


def test_jsonl_exporter_write_and_timestamp_alignment(tmp_path):
    fps = 25.0
    cal = CalibrationRecord(valid=False, status=CalibrationStatus.INSUFFICIENT_KEYPOINTS.value, num_keypoints=0)
    with JsonlFrameExporter(tmp_path) as exporter:
        for i in range(4):
            exporter.write(FrameRecord(frame_id=i, timestamp_s=i / fps, calibration=cal))
    lines = (tmp_path / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    for idx, line in enumerate(lines):
        row = json.loads(line)
        assert row["frame_id"] == idx
        assert row["timestamp_s"] == pytest.approx(idx / fps)


def test_unified_pipeline_mocked_end_to_end(tmp_path):
    """Run UnifiedCVPipeline on a synthetic 5-frame video with mocked stages (no weights)."""
    video = tmp_path / "synth.mp4"
    fps = 25.0
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for _ in range(5):
        writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
    writer.release()

    class _DummyTransformer:
        def transform_points(self, pts: np.ndarray) -> np.ndarray:
            # Map inside 12000x7000 cm pitch
            return np.full((len(pts), 2), [6000.0, 3500.0], dtype=np.float32)

    call_idx = {"n": 0}

    def detect_players(_frame):
        return sv.Detections(
            xyxy=np.array([[40.0, 40.0, 80.0, 120.0]], dtype=np.float32),
            confidence=np.array([0.92], dtype=np.float32),
            class_id=np.array([PLAYER_CLASS_ID], dtype=int),
        )

    def track_players(det):
        det.tracker_id = np.array([7], dtype=int)
        return det

    def detect_pitch(_frame):
        # Frame 2 simulates <4 keypoints; other frames valid
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 2:
            return np.zeros((4, 2), dtype=np.float32)
        return np.array([[10, 10], [300, 10], [300, 170], [10, 170]], dtype=np.float32)

    def calibrate(kps):
        if int(((kps[:, 0] > 1) & (kps[:, 1] > 1)).sum()) < 4:
            return CalibrationRecord(valid=False, status=CalibrationStatus.INSUFFICIENT_KEYPOINTS.value, num_keypoints=0), None
        return CalibrationRecord(
            valid=True,
            status=CalibrationStatus.OK.value,
            num_keypoints=4,
            reproj_err_px_median=1.0,
            homography=np.eye(3).tolist(),
        ), _DummyTransformer()

    def detect_ball(_frame, frame_idx):
        if frame_idx % 2 != 0:
            return sv.Detections.empty(), False
        return sv.Detections(
            xyxy=np.array([[100.0, 90.0, 110.0, 100.0]], dtype=np.float32),
            confidence=np.array([0.85], dtype=np.float32),
            class_id=np.array([0], dtype=int),
        ), True

    stages = PipelineStages(
        detect_players=detect_players,
        track_players=track_players,
        detect_pitch=detect_pitch,
        calibrate=calibrate,
        fit_teams=lambda _crops: None,
        predict_teams=lambda crops: np.zeros(len(crops), dtype=int),
        detect_ball=detect_ball,
    )
    out_dir = tmp_path / "out"
    pipe = UnifiedCVPipeline(stages=stages, device="cpu", half=False, ball_stride=2)
    summary = pipe.run(video, out_dir)

    assert summary["frames_processed"] == 5
    assert summary["calibration_ok_frames"] == 4
    assert summary["calibration_fail_frames"] == 1
    assert summary["observed_positions"] == 4
    assert summary["missing_positions"] == 1
    assert summary["unique_tracks"] == 1

    lines = [json.loads(line) for line in (out_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 5
    # Frame 2 had invalid calibration -> player AND ball must be MISSING with null pitch_position
    f2 = lines[2]
    assert f2["calibration"]["valid"] is False
    assert f2["players"][0]["pitch_position"] is None
    assert f2["players"][0]["position_source"] == "MISSING"
    assert f2["ball"]["detected"] is True
    assert f2["ball"]["pitch_position"] is None
    assert f2["ball"]["position_source"] == "MISSING"


# ---------------------------------------------------------------------------
# Real GPU/CPU inference test (explicitly marked @pytest.mark.inference)
# ---------------------------------------------------------------------------


def _mock_upgraded(monkeypatch, frames_count=14, dropout=False, ball=False):
    """Mock model/slicer boundaries; execute real calibration, voter and ball engines."""
    from types import SimpleNamespace
    from sports.configs.soccer import SoccerPitchConfiguration
    import backend.cv.pipeline.unified as module

    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    image = cv2.GaussianBlur(image, (5, 5), 0.8)
    frames = [image.copy() for _ in range(frames_count)]
    monkeypatch.setattr(module, "validate_video", lambda path: dict(
        fps=25, frames=frames_count, width=640, height=360))
    monkeypatch.setattr(sv, "get_video_frames_generator",
                        lambda path, stride=1: iter(frames[::stride]))
    monkeypatch.setattr(sv.Detections, "from_ultralytics", lambda result: result.detections)
    monkeypatch.setattr(sv.KeyPoints, "from_ultralytics", lambda result: result.keypoints)
    vertices = np.asarray(SoccerPitchConfiguration().vertices)
    xy = vertices * [0.03, 0.04] + [50, 50]
    calls = {"pitch": 0, "ball": [], "queries": 0, "fit_shapes": [], "fullscan": 0}

    def players(frame, **kwargs):
        return [SimpleNamespace(detections=sv.Detections(
            xyxy=np.array([[120., 80., 160., 180.]]), class_id=np.array([2]),
            confidence=np.array([0.9])))]

    def pitch(frame, **kwargs):
        index = calls["pitch"]
        calls["pitch"] += 1
        points = np.zeros_like(xy) if dropout and index == 1 else xy
        return [SimpleNamespace(keypoints=SimpleNamespace(
            xy=points[None], confidence=np.full((1, 32), 0.99)))]

    def ball_model(frame, **kwargs):
        index = len(calls["ball"])
        calls["ball"].append((frame.shape, kwargs))
        det = sv.Detections.empty()
        # First full scan observes, six ROI misses force loss, second scan reacquires.
        if index in (0, 7):
            det = sv.Detections(xyxy=np.array([[296., 196., 304., 204.]]),
                                confidence=np.array([0.9]), class_id=np.array([0]))
        return [SimpleNamespace(detections=det)]

    class Slicer:
        def __init__(self, callback, **kwargs):
            self.callback = callback

        def __call__(self, frame):
            calls["fullscan"] += 1
            return self.callback(frame)

    monkeypatch.setattr(sv, "InferenceSlicer", Slicer)
    bundle = SimpleNamespace(player_model=players, pitch_model=pitch, device="cpu", half=False,
                             team_model_path=None, ball_model=ball_model if ball else None)
    stages = build_upgraded_stages(bundle, enable_ball=ball, enable_team=True)

    def track(det):
        det.tracker_id = np.array([7] * len(det))
        return det

    def predict(crops):
        calls["queries"] += len(crops)
        return np.zeros(len(crops), dtype=int)

    stages.track_players = track
    stages.track_players_frame = None
    stages.fit_teams = lambda crops: calls["fit_shapes"].extend(c.shape for c in crops)
    stages.predict_teams = predict
    return stages, calls


def test_upgraded_real_cpu_flow_and_locked_query_skipping_mocked_models(tmp_path, monkeypatch):
    stages, calls = _mock_upgraded(monkeypatch, dropout=True)
    out = tmp_path / "upgraded"
    summary = UnifiedCVPipeline(stages, enable_ball=False).run(tmp_path / "synthetic.mp4", out)
    rows = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    assert summary["engine"] == "upgraded"
    assert summary["calibration_status_counts"]["RECOVERED_FLOW"] == 1
    assert rows[1]["calibration"]["source"] == "ESTIMATED"
    assert rows[1]["players"][0]["position_source"] == "ESTIMATED"
    assert rows[1]["players"][0]["pitch_position"] is not None
    assert rows[0]["calibration"]["num_inliers"] == 32
    assert calls["queries"] == summary["siglip_queries_executed"] == 8
    assert summary["siglip_queries_skipped"] == 6
    assert calls["fit_shapes"] == [(40, 24, 3)]  # torso of 40x100 bbox


def test_upgraded_ball_roi_coast_loss_and_fullscan_mocked_models(tmp_path, monkeypatch):
    stages, calls = _mock_upgraded(monkeypatch, frames_count=8, ball=True)
    out = tmp_path / "ball"
    summary = UnifiedCVPipeline(stages).run(tmp_path / "synthetic.mp4", out)
    rows = [json.loads(line) for line in (out / "frames.jsonl").read_text().splitlines()]
    assert summary["ball_fullscan_frames"] == calls["fullscan"] == 2
    assert summary["ball_roi_frames"] == 6
    assert summary["ball_observed_frames"] == 2
    assert summary["ball_estimated_frames"] == 5
    assert summary["ball_missing_frames"] == 1
    assert all(call[1]["imgsz"] == 640 for call in calls["ball"])
    for row in rows[1:6]:
        assert row["ball"]["detected"] is False
        assert row["ball"]["bbox_xyxy"] is None
        assert row["ball"]["position_source"] == "ESTIMATED"
    assert rows[6]["ball"]["pixel_position"] is None
    assert rows[7]["ball"]["detected"] is True


def test_upgraded_invalid_calibration_never_leaks_coast_pitch(tmp_path, monkeypatch):
    stages, _ = _mock_upgraded(monkeypatch, frames_count=3, ball=True)
    stages.calibrate_frame = lambda xy, conf, frame: (
        CalibrationRecord(False, "VALIDATION_FAILED", 8), None)
    out = tmp_path / "invalid"
    summary = UnifiedCVPipeline(stages).run(tmp_path / "synthetic.mp4", out)
    assert summary["calibration_missing_frames"] == 3
    assert summary["ball_estimated_frames"] == 2
    for line in (out / "frames.jsonl").read_text().splitlines():
        row = json.loads(line)
        for item in row["players"] + [row["ball"]]:
            assert item["pitch_position"] is None and item["position_source"] == "MISSING"
    assert row["ball"]["tracking_source"] == "ESTIMATED"


@pytest.mark.parametrize("status", ["COLLINEAR_KEYPOINTS", "RANSAC_FAILED", "VALIDATION_FAILED",
                                   "RECOVERY_EXHAUSTED", "INSUFFICIENT_KEYPOINTS"])
def test_extended_failure_schema_is_backward_compatible(status):
    assert CalibrationRecord(False, status, 0).to_dict()["source"] == "MISSING"


def test_coasted_schema_and_invalid_frame_invariants():
    calibration = CalibrationRecord(True, "RECOVERED_FLOW", 0, source="ESTIMATED", confidence=0.5)
    ball = BallRecord(False, pixel_position=[10, 20], pitch_position=[1, 2],
                      position_source="ESTIMATED", tracking_source="ESTIMATED")
    FrameRecord(0, 0, calibration, ball=ball)
    with pytest.raises(ValueError):
        BallRecord(False, bbox_xyxy=[1, 2, 3, 4], pixel_position=[2, 3], position_source="ESTIMATED")
    with pytest.raises(ValueError):
        BallRecord(False, position_source="ESTIMATED")
    with pytest.raises(ValueError):
        FrameRecord(0, 0, CalibrationRecord(False, "VALIDATION_FAILED", 4), ball=ball)


def test_telemetry_denominators_clear_invalid_gaps_and_keep_known_team_sequence():
    from backend.cv.pipeline.telemetry import PipelineTelemetry
    metrics = PipelineTelemetry()

    def player(tid, pitch, team, valid=True):
        return PlayerRecord(tid, 2, "player", team, [0, 0, 10, 10], [5, 10], pitch,
                            0.9, valid, "MISSING" if not valid else "INVALID" if pitch is None else "OBSERVED")

    metrics.observe(FrameRecord(0, 0, CalibrationRecord(True, "OK", 4, 1),
                                 [player(1, [0, 0], 0)]))
    metrics.observe(FrameRecord(1, .04, CalibrationRecord(True, "OK", 4, 3),
                                 [player(1, [3, 0], 0), player(2, None, 1)]))
    metrics.observe(FrameRecord(2, .08, CalibrationRecord(False, "VALIDATION_FAILED", 4),
                                 [player(1, None, None, False)]))
    metrics.observe(FrameRecord(3, .12, CalibrationRecord(True, "OK", 4, 2),
                                 [player(1, [50, 0], 1)]))
    result = metrics.summary()
    assert result["projection_samples"] == 4 and result["out_of_pitch_rate_pct"] == 25
    assert result["step_samples"] == 1 and result["step_jumps_gt_2m_pct"] == 100
    assert result["team_transitions"] == 2 and result["team_flip_rate_pct"] == 50
    assert result["reproj_err_px_median"] == 2


@pytest.mark.parametrize("engine", [None, "baseline"])
def test_cli_defaults_upgraded_and_explicit_baseline_selects_original_builder(monkeypatch, tmp_path, engine):
    from types import SimpleNamespace
    import backend.cv.pipeline.unified as module
    selected = []
    monkeypatch.setattr(module, "detect_device", lambda device: "cpu")
    monkeypatch.setattr(module.ModelBundle, "load", lambda **kw: SimpleNamespace(device="cpu", half=False))
    monkeypatch.setattr(module, "build_default_stages", lambda *a, **kw: selected.append("baseline") or object())
    monkeypatch.setattr(module, "build_upgraded_stages", lambda *a, **kw: selected.append("upgraded") or object())

    class Pipeline:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            return {"mocked": True}

    monkeypatch.setattr(module, "UnifiedCVPipeline", Pipeline)
    argv = ["--input", str(tmp_path / "fake.mp4"), "--output", str(tmp_path)]
    if engine:
        argv += ["--engine", engine]
    assert module.main(argv) == 0
    assert selected == [engine or "upgraded"]


def test_upgraded_keeper_prefers_pitch_and_falls_back_without_mixing(monkeypatch):
    import backend.cv.pipeline.unified as module
    from backend.cv.team import TrackTeamVoter
    tracked = sv.Detections(xyxy=np.array([[10., 10, 30, 110], [210., 10, 230, 110],
                                         [20., 10, 40, 110]]),
                            class_id=np.array([2, 2, 1]), tracker_id=np.array([7, 8, 9]))
    voter = TrackTeamVoter(min_votes_for_label=1)
    stages = PipelineStages(lambda f: tracked, lambda d: d, lambda f: np.empty((0, 2)),
                            lambda k: (None, None), predict_teams=lambda c: np.array([0, 1]),
                            engine="upgraded", team_voter=voter)
    calls = []

    class Projection:
        def project_points_m(self, pts):
            return [[p[0] / 10, p[1] / 10] for p in pts], ["OBSERVED"] * len(pts)

    monkeypatch.setattr(module, "resolve_goalkeeper_team",
                        lambda g, t0, t1: calls.append((g, t0, t1)) or 0)
    pipe = UnifiedCVPipeline(stages)
    counts = dict(siglip_queries_executed=0, siglip_queries_skipped=0, siglip_crops_rejected=0)
    pipe._voted_teams(np.zeros((150, 250, 3), np.uint8), 0, tracked,
                      CalibrationRecord(True, "OK", 4), Projection(), counts)
    np.testing.assert_allclose(calls[-1][0], [3, 11])
    pipe._voted_teams(np.zeros((150, 250, 3), np.uint8), 1, tracked,
                      CalibrationRecord(False, "VALIDATION_FAILED", 4), None, counts)
    np.testing.assert_allclose(calls[-1][0], [30, 110])


def test_unified_pipeline_scene_cut_and_cmc_tracker_integration(tmp_path):
    """SceneCutDetector triggers synchronized reset and CMC tracker stats persist to run_summary."""
    from backend.cv.tracking import CMCAwarePlayerTracker, SceneCutDetector

    video = tmp_path / "cut.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 180))
    green = np.full((180, 320, 3), (40, 130, 40), dtype=np.uint8)
    bright = np.full((180, 320, 3), (245, 240, 250), dtype=np.uint8)
    for f in (green, green, bright, bright):
        writer.write(f)
    writer.release()

    resets = {"count": 0}
    cmc_tracker = CMCAwarePlayerTracker(minimum_consecutive_frames=1)
    cut_det = SceneCutDetector(hist_diff_threshold=0.35, gray_mad_threshold=30.0)

    def on_cut():
        resets["count"] += 1
        cmc_tracker.reset()

    stages = PipelineStages(
        detect_players=lambda _f: sv.Detections(
            xyxy=np.array([[40.0, 40.0, 80.0, 120.0]], dtype=np.float32),
            confidence=np.array([0.95], dtype=np.float32),
            class_id=np.array([PLAYER_CLASS_ID], dtype=int),
        ),
        track_players=lambda d: d,
        detect_pitch=lambda _f: np.zeros((0, 2), dtype=np.float32),
        calibrate=lambda _k: (CalibrationRecord(False, CalibrationStatus.INSUFFICIENT_KEYPOINTS.value, 0), None),
        engine="upgraded",
        scene_cut_detector=cut_det,
        track_players_frame=lambda fid, dets, frm: cmc_tracker.update(fid, dets, frame_bgr=frm),
        on_scene_cut=on_cut,
        tracking_stats=cmc_tracker.get_stats,
    )
    out = tmp_path / "out"
    summary = UnifiedCVPipeline(stages=stages, device="cpu", enable_ball=False, enable_team=False).run(video, out)
    assert resets["count"] == 1
    assert summary["scene_cuts_detected"] == 1
    assert summary["raw_bytetrack_ids"] >= 1
    assert summary["canonical_ids"] >= 1
    assert summary["stitched_merges"] == 0


@pytest.mark.inference
def test_unified_pipeline_real_inference_30_frames(tmp_path):
    video = os.environ.get("PITCHVISION_TEST_VIDEO")
    if not video:
        pytest.skip("PITCHVISION_TEST_VIDEO required for real unified pipeline inference test")
    out_dir = tmp_path / "real_30f"
    code = unified_main([
        "--input", video,
        "--output", str(out_dir),
        "--device", "auto",
        "--ball-stride", "10",
        "--max-frames", "30",
    ])
    assert code == 0
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["frames_processed"] == 30
    assert summary["total_player_records"] > 0

    lines = (out_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 30
    fps = summary["video_meta"]["fps"]
    for idx, line in enumerate(lines):
        row = json.loads(line)
        assert row["frame_id"] == idx
        assert row["timestamp_s"] == pytest.approx(idx / fps)
        if not row["calibration"]["valid"]:
            for p in row["players"]:
                assert p["pitch_position"] is None
                assert p["position_source"] == "MISSING"
