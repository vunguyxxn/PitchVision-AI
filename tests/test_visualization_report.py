"""Synthetic CPU rendering/report checks; no inference or real-match metrics."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.visualization import (RadarConfig, draw_fifa_pitch, render_radar_frame,
    compose_radar_overlay, build_match_report, save_match_report)
from backend.visualization.radar import TEAM_COLORS


def test_fifa_pitch_shape_dtype_and_meter_landmarks():
    image = draw_fifa_pitch()
    assert image.shape == (456, 678, 3) and image.dtype == np.uint8
    # Default scale is exactly 6px/m, isotropic in x and y.
    for x, y in [(0, 0), (52.5, 0), (52.5, 34), (11, 34), (94, 34),
                 (16.5, (68-40.32)/2), (5.5, (68-18.32)/2)]:
        px, py = np.rint([24+6*x, 24+6*y]).astype(int)
        assert image[py-1:py+2, px-1:px+2].max() >= 220


def radar_input(source="OBSERVED", valid=True):
    return dict(calibration=dict(valid=valid, status="RECOVERED_FLOW" if source == "ESTIMATED" else "OK",
                                 source=source), players=[dict(track_id=None, team_id=0, role="player",
                pitch_position=[25, 25], position_source=source)], ball=None)


def test_observed_solid_estimated_hollow_and_voronoi():
    observed = render_radar_frame(radar_input())
    estimated = render_radar_frame(radar_input("ESTIMATED"), voronoi_grid=[[0, 1], [-1, 0]])
    center = (174, 174)
    np.testing.assert_array_equal(observed[center], TEAM_COLORS[0])
    assert not np.array_equal(estimated[center], TEAM_COLORS[0])
    assert np.array_equal(estimated[center[0], center[1]+5], TEAM_COLORS[0])
    assert not np.array_equal(observed[:22], estimated[:22])  # calibration badges differ


@pytest.mark.parametrize("source", ["MISSING", "INVALID"])
def test_missing_invalid_points_never_drawn(source):
    frame = radar_input(source)
    empty = {**frame, "players": []}
    np.testing.assert_array_equal(render_radar_frame(frame), render_radar_frame(empty))


def test_invalid_calibration_suppresses_even_stale_coordinates_and_tint():
    frame = radar_input(valid=False)
    frame["ball"] = dict(pitch_position=[20, 20], position_source="OBSERVED")
    empty = dict(calibration=dict(valid=False), players=[], ball=None)
    np.testing.assert_array_equal(render_radar_frame(frame, voronoi_grid=[[0]]), render_radar_frame(empty))


def test_nonfinite_outside_points_ignored_and_render_does_not_mutate():
    frame = radar_input()
    frame["players"] = [dict(position_source="OBSERVED", pitch_position=p)
                        for p in ([np.nan, 2], [5, np.inf], [-1, 2], [106, 20])]
    original = copy.deepcopy(frame)
    np.testing.assert_array_equal(render_radar_frame(frame), render_radar_frame({**frame, "players": []}))
    assert frame["players"][2] == original["players"][2]


def test_overlay_bottom_center_independent_copy_and_tiny_frame():
    video = np.full((180, 320, 3), 10, np.uint8)
    radar = np.full((68, 105, 3), 200, np.uint8)
    before, radar_before = video.copy(), radar.copy()
    output = compose_radar_overlay(video, radar, opacity=.5, width_ratio=.5)
    assert output.shape == video.shape and output.dtype == video.dtype
    np.testing.assert_array_equal(video, before)
    np.testing.assert_array_equal(radar, radar_before)
    assert not np.shares_memory(output, video)
    assert np.all(output[-1, 80:240] == 105)
    assert np.all(output[:50] == 10)
    assert compose_radar_overlay(np.zeros((1, 1, 3), np.uint8), radar).shape == (1, 1, 3)
    np.testing.assert_array_equal(compose_radar_overlay(video, radar, opacity=0), video)


def test_ensure_h264_mp4_transcodes_mp4v_to_h264_and_is_idempotent(tmp_path: Path):
    import cv2
    from backend.visualization.radar import ensure_h264_mp4, read_video_fourcc

    mp4_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 90))
    assert writer.isOpened()
    try:
        frame = np.zeros((90, 160, 3), dtype=np.uint8)
        for _ in range(3):
            writer.write(frame)
    finally:
        writer.release()

    assert read_video_fourcc(mp4_path) not in {"h264", "avc1"}
    ensure_h264_mp4(mp4_path)
    assert read_video_fourcc(mp4_path) in {"h264", "avc1"}

    mtime_before = mp4_path.stat().st_mtime_ns
    ensure_h264_mp4(mp4_path)
    assert mp4_path.stat().st_mtime_ns == mtime_before


@pytest.mark.parametrize("kwargs", [dict(width_px=0), dict(padding_px=-1), dict(pitch_width_m=np.nan)])
def test_bad_radar_config(kwargs):
    with pytest.raises(ValueError):
        RadarConfig(**kwargs)


def test_bad_overlay_and_grid():
    with pytest.raises(ValueError):
        render_radar_frame(radar_input(), voronoi_grid=[[2]])
    for kwargs in (dict(opacity=2), dict(width_ratio=0)):
        with pytest.raises(ValueError):
            compose_radar_overlay(np.zeros((2, 2, 3), np.uint8), draw_fifa_pitch(), **kwargs)
    with pytest.raises(ValueError):
        compose_radar_overlay(np.zeros((2, 2)), draw_fifa_pitch())


def synthetic_rows():
    rows = []
    base = [(1, 0, "player", 10, 15), (2, 0, "player", 25, 15),
            (3, 0, "player", 10, 35), (4, 0, "player", 25, 35),
            (5, 1, "player", 70, 15), (6, 1, "player", 85, 15),
            (7, 1, "player", 70, 35), (8, 1, "player", 85, 35),
            (9, 0, "goalkeeper", 5, 34), (10, None, "referee", 50, 30)]
    for f in range(20):
        valid = f < 18
        players = [dict(track_id=tid, role=role, team_id=team,
                        pitch_position=[x+f*.04, y] if valid else None,
                        position_source="OBSERVED" if valid else "MISSING",
                        position_confidence=.9, calibration_valid=valid)
                   for tid, team, role, x, y in base]
        ball_x = 10+f*.04 if f < 5 else 25+f*.04 if f >= 10 else 17+f*.04
        rows.append(dict(frame_id=f, timestamp_s=f*.04,
            calibration=dict(valid=valid, status="OK" if valid else "INSUFFICIENT_KEYPOINTS"),
            players=players, ball=dict(detected=valid, pitch_position=[ball_x, 15] if valid else None,
                                       position_source="OBSERVED" if valid else "MISSING")))
    return rows


def write_jsonl(tmp_path, rows):
    path = tmp_path / "frames.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def test_twenty_frame_end_to_end_report_pass_shapes_players_and_json(tmp_path):
    path = write_jsonl(tmp_path, synthetic_rows())
    report = build_match_report(path)
    assert set(report) == {"schema_version", "source_jsonl", "pitch_dimensions_m", "summary_meta",
                           "players", "teams", "tactical_spatial", "possession", "events", "passing_networks", "honesty_notes"}
    assert report["pitch_dimensions_m"] == dict(length=105, width=68)
    assert len(report["players"]) == 9 and "10" not in report["players"]  # referee excluded
    analytics = report["players"]["1"]["analytics"]
    assert analytics["valid_samples"] == 18 and analytics["missing_samples"] == 2
    assert analytics["total_distance_m"] == pytest.approx(.64, abs=.001)  # causal EMA displacement
    assert np.sum(analytics["heatmap_grid"]) == pytest.approx(1)
    assert report["teams"]["0"]["valid_frames"] == 18
    assert report["teams"]["0"]["mean_width_m"] == 20
    assert report["teams"]["0"]["mean_length_m"] == 15
    assert report["teams"]["0"]["valid_frame_rate_pct"] == 90
    assert report["tactical_spatial"]["voronoi"]["valid_frames"] == 18
    assert report["possession"]["controlled_frames"] == 13
    assert report["possession"]["free_ball_frames"] == 5
    assert report["possession"]["unknown_frames"] == 2
    # This legacy fixture jumps 15.24m in .24s (63.5m/s). TASK-P04-08
    # correctly rejects it; valid 10m/1s transfers are covered in event tests.
    assert report["events"] == []
    assert report["passing_networks"]["0"]["total_passes"] == 0
    assert any("not full-match" in note for note in report["honesty_notes"])
    output = save_match_report(report, tmp_path / "report.json")
    assert json.loads(output.read_text(encoding="utf-8")) == report
    json.dumps(report, allow_nan=False)


def test_custom_dimensions_override_old_heatmap_default(tmp_path):
    rows = synthetic_rows()[:1]
    rows[0]["players"][0]["pitch_position"] = [100, 60]
    path = write_jsonl(tmp_path, rows)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(dict(pitch_length_m=100, pitch_width_m=60, diagnostic=float("nan"))))
    report = build_match_report(path, summary)
    assert report["players"]["1"]["analytics"]["heatmap_grid"][7][11] == 1
    assert report["summary_meta"]["run_summary"]["diagnostic"] is None
    assert "100 x 60" in report["players"]["1"]["analytics"]["pitch_assumption_note"]


@pytest.mark.parametrize("empty", [True, False])
def test_empty_all_missing_report_has_no_fabricated_metrics(tmp_path, empty):
    rows = [] if empty else [dict(frame_id=0, timestamp_s=0, calibration=dict(valid=False, status="MISSING"),
                                  players=[], ball=dict(position_source="MISSING", pitch_position=None))]
    report = build_match_report(write_jsonl(tmp_path, rows))
    assert report["players"] == {} and report["events"] == []
    assert report["teams"]["0"]["mean_width_m"] is None
    assert report["tactical_spatial"]["voronoi"]["team0_mean_share"] is None
    assert report["possession"]["team0_share_of_controlled_pct"] is None


def test_estimated_inputs_preserved_and_missing_ball_breaks_events(tmp_path):
    rows = synthetic_rows()
    rows[7]["ball"] = dict(position_source="MISSING", pitch_position=None)
    for row in rows[:18]:
        row["players"][0]["position_source"] = "ESTIMATED"
    report = build_match_report(write_jsonl(tmp_path, rows))
    assert report["events"] == []
    assert report["players"]["1"]["analytics"]["estimated_samples"] == 18
    assert report["possession"]["unknown_frames"] == 3


def test_cleaner_outlier_does_not_enter_team_geometry_or_possession(tmp_path):
    rows = synthetic_rows()[:4]
    rows[1]["players"][0]["pitch_position"] = [80, 60]
    rows[1]["ball"]["pitch_position"] = [80, 60]
    report = build_match_report(write_jsonl(tmp_path, rows))
    assert report["players"]["1"]["analytics"]["outlier_samples"] == 1
    assert report["teams"]["0"]["valid_frames"] == 3  # only three remaining outfield players at frame 1
    assert report["possession"]["free_ball_frames"] == 1
    assert report["events"] == []


def test_coasted_ball_draws_ring_and_is_usable_without_detection_claim(tmp_path):
    frame = radar_input()
    frame["players"] = []
    frame["ball"] = dict(detected=False, position_source="ESTIMATED", pitch_position=[25, 25])
    radar = render_radar_frame(frame)
    assert not np.array_equal(radar[174, 174], [245, 245, 245])
    rows = synthetic_rows()[:4]
    for row in rows:
        row["ball"]["position_source"] = "ESTIMATED"
        row["ball"]["detected"] = False
    report = build_match_report(write_jsonl(tmp_path, rows))
    assert report["possession"]["controlled_frames"] == 4
    assert any("ESTIMATED" in note for note in report["honesty_notes"])


def test_reject_bad_dimensions_unsorted_jsonl_and_nonfinite_save(tmp_path):
    summary = tmp_path / "summary.json"; summary.write_text('{"pitch_length_m":0}')
    with pytest.raises(ValueError):
        build_match_report(write_jsonl(tmp_path, []), summary)
    rows = synthetic_rows()
    with pytest.raises(ValueError):
        build_match_report(write_jsonl(tmp_path, rows[::-1]))
    with pytest.raises(ValueError):
        save_match_report({"bad": float("inf")}, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_import_loads_no_models():
    code = ("import sys; import backend.visualization; "
            "assert not ({'torch','ultralytics','transformers','scipy'} & set(sys.modules))")
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
