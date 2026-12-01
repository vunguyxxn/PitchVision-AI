"""Synthetic CPU unit tests; no CV/model imports or real inference claims."""
from dataclasses import FrozenInstanceError
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from backend.data_engine import (
    TrackSample, TrackSeries, TrajectoryConfig, clean_track_trajectory,
    compute_track_kinematics, load_tracks_from_jsonl,
)


def sample(frame, x=None, y=0., source="OBSERVED", time=None):
    return TrackSample(frame, frame * .04 if time is None else time, 7, "player", 0,
                       x, y if x is not None else None, source, .8)


def clean(samples, alpha=1, **kwargs):
    return clean_track_trajectory(TrackSeries(7, "player", samples),
                                  TrajectoryConfig(smoothing_alpha=alpha, **kwargs))


def write_rows(tmp_path, rows):
    path = tmp_path / "frames.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def row(frame, source="OBSERVED", point=None, role="player", tid=7):
    return dict(frame_id=frame, timestamp_s=frame * .04, players=[dict(
        track_id=tid, role=role, team_id=0, pitch_position=point,
        position_source=source, position_confidence=.8)])


def test_loader_round_trip_sources_sorted_existing_frames_and_roles(tmp_path):
    rows = [row(5, "INVALID"), row(0, point=[1., 2.]), row(3, "MISSING"),
            row(4, "ESTIMATED", [1.2, 2.1]), row(6, point=[4., 5.], role="goalkeeper", tid=8),
            row(6, point=[6., 7.], role="referee", tid=9), row(7, tid=None)]
    tracks = load_tracks_from_jsonl(write_rows(tmp_path, rows))
    assert set(tracks) == {7, 8, 9}
    assert [s.frame_id for s in tracks[7].samples] == [0, 3, 4, 5]
    assert [s.position_source for s in tracks[7].samples] == ["OBSERVED", "MISSING", "ESTIMATED", "INVALID"]
    assert tracks[7].samples[1].pitch_x_m is None
    assert tracks[7].samples[2].position_confidence == .8
    assert tracks[8].role == "goalkeeper" and tracks[9].role == "referee"
    with pytest.raises(FrozenInstanceError):
        tracks[7].samples[0].frame_id = 99


@pytest.mark.parametrize("source,point", [("MISSING", [1, 2]), ("INVALID", [1, 2]),
                                        ("OBSERVED", None), ("ESTIMATED", [float('nan'), 2]),
                                        ("OTHER", None), ("OBSERVED", [1]), ("OBSERVED", [1, 2, 3])])
def test_loader_rejects_bad_positions(tmp_path, source, point):
    with pytest.raises(ValueError, match="JSONL line 1"):
        load_tracks_from_jsonl(write_rows(tmp_path, [row(0, source, point)]))


def test_loader_invalid_calibration_and_duplicate_or_bad_time(tmp_path):
    bad = row(0, point=[1, 2]); bad["calibration"] = {"valid": False}
    with pytest.raises(ValueError):
        load_tracks_from_jsonl(write_rows(tmp_path, [bad]))
    for rows in ([row(0, point=[0, 0])] * 2,
                 [row(0, point=[0, 0]), {**row(1, point=[0, 0]), "timestamp_s": 0}]):
        with pytest.raises(ValueError, match="strictly increase"):
            load_tracks_from_jsonl(write_rows(tmp_path, rows))


def test_loader_fps_fallback_does_not_override_timestamps(tmp_path):
    first, second = row(5, point=[1, 2]), row(6, point=[1, 2])
    del first["timestamp_s"]
    second["timestamp_s"] = 1.0
    path = write_rows(tmp_path, [first, second])
    tracks = load_tracks_from_jsonl(path, fps=25)
    assert [s.timestamp_s for s in tracks[7].samples] == [.2, 1.0]
    with pytest.raises(ValueError):
        load_tracks_from_jsonl(path)
    with pytest.raises(ValueError):
        load_tracks_from_jsonl(path, fps=0)


def test_empty_file_blank_lines_and_malformed_json(tmp_path):
    p = tmp_path / "frames.jsonl"; p.write_text("\n\n")
    assert load_tracks_from_jsonl(p) == {}
    p.write_text("{broken}\n")
    with pytest.raises(ValueError, match="line 1"):
        load_tracks_from_jsonl(p)


def test_constant_runner_exact_without_smoothing_and_default_ema_bias():
    series = TrackSeries(7, "player", [sample(f, .2 * f) for f in range(51)])
    exact = compute_track_kinematics(clean_track_trajectory(series, TrajectoryConfig(smoothing_alpha=1)))
    assert exact["total_distance_m"] == pytest.approx(10)
    assert exact["mean_speed_mps"] == pytest.approx(5)
    assert exact["max_speed_mps"] == pytest.approx(5)
    assert exact["observed_duration_s"] == pytest.approx(2)
    assert exact["outlier_samples"] == 0 and exact["valid_samples"] == 51
    default = compute_track_kinematics(clean_track_trajectory(series))
    assert default["total_distance_m"] == pytest.approx(10, abs=.21)
    assert default["mean_speed_mps"] == pytest.approx(5, abs=.11)


def test_teleport_is_flagged_before_smoothing_and_breaks_segment():
    samples = [sample(0, 0), sample(1, 8), sample(2, .4), sample(3, .6)]
    cleaned = clean(samples, alpha=.01)
    spike = cleaned[1]
    assert spike.is_outlier and spike.clean_source == "INVALID"
    assert spike.pitch_x_m == 8 and spike.position_source == "OBSERVED"
    assert spike.clean_x_m is None and spike.clean_y_m is None and spike.speed_mps is None
    assert cleaned[2].clean_x_m == .4 and cleaned[2].speed_mps is None
    metrics = compute_track_kinematics(cleaned)
    assert metrics["outlier_samples"] == metrics["invalid_samples"] == 1
    assert metrics["total_distance_m"] == pytest.approx(.002)
    assert samples[1].pitch_x_m == 8  # input was not changed


def test_ema_is_causal_and_preserves_estimated_evidence():
    cleaned = clean([sample(0, 0), sample(1, .2, source="ESTIMATED"), sample(2, .4)], alpha=.5)
    assert [s.clean_x_m for s in cleaned] == pytest.approx([0, .1, .25])
    assert cleaned[1].clean_source == "ESTIMATED"
    assert cleaned[1].speed_mps == pytest.approx(2.5)
    assert compute_track_kinematics(cleaned)["estimated_samples"] == 1


@pytest.mark.parametrize("gap_source", ["MISSING", "INVALID"])
def test_explicit_gap_breaks_even_when_short(gap_source):
    cleaned = clean([sample(0, 0), sample(1, .2), sample(2, source=gap_source),
                     sample(3, 50), sample(4, 50.2)], alpha=.5)
    assert cleaned[2].clean_x_m is None and cleaned[2].clean_source == gap_source
    assert cleaned[3].clean_x_m == 50 and cleaned[3].speed_mps is None
    metrics = compute_track_kinematics(cleaned)
    assert metrics["total_distance_m"] == pytest.approx(.2)
    assert metrics["observed_duration_s"] == pytest.approx(.08)

    # Analytics cannot reconnect a segment boundary with a looser threshold.
    assert compute_track_kinematics(cleaned, max_gap_s=2)["total_distance_m"] == pytest.approx(.2)
    assert not any(s.is_outlier for s in cleaned)


def test_long_unrecorded_gap_no_interpolation_or_phantom_distance():
    cleaned = clean([sample(0, 0), sample(1, .2), sample(30, 100), sample(31, 100.2)])
    assert len(cleaned) == 4 and cleaned[2].clean_x_m == 100
    metrics = compute_track_kinematics(cleaned)
    assert metrics["total_distance_m"] == pytest.approx(.4)
    assert metrics["observed_duration_s"] == pytest.approx(.08)
    assert compute_track_kinematics(cleaned, max_gap_s=2)["total_distance_m"] == pytest.approx(.4)


def test_physical_speed_and_gap_boundaries():
    accepted = clean([sample(0, 0), sample(1, .5)])  # exactly 12.5 m/s
    assert not accepted[1].is_outlier
    assert clean([sample(0, 0), sample(1, .5001)])[1].is_outlier
    boundary = clean([sample(0, 0, time=.4), sample(1, 1, time=.6)], alpha=.5)
    assert boundary[1].clean_x_m == pytest.approx(.5)
    assert compute_track_kinematics(boundary)["total_distance_m"] == pytest.approx(.5)


@pytest.mark.parametrize("samples", [[], [sample(0, 0)],
                                     [sample(0, 0), sample(1, source="MISSING"), sample(2, .4)],
                                     [sample(0, 0), sample(20, 4)]])
def test_without_valid_consecutive_interval_metrics_are_null(samples):
    metrics = compute_track_kinematics(clean(samples))
    assert metrics["total_distance_m"] is metrics["mean_speed_mps"] is metrics["max_speed_mps"] is None
    assert metrics["observed_duration_s"] == 0


def test_stationary_valid_interval_is_real_zero():
    metrics = compute_track_kinematics(clean([sample(0, 1), sample(1, 1)]))
    assert metrics["total_distance_m"] == metrics["mean_speed_mps"] == 0


@pytest.mark.parametrize("kwargs", [dict(smoothing_alpha=0), dict(max_gap_s=0),
                                   dict(max_player_speed_mps=-1), dict(smoothing_alpha=float('nan'))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        TrajectoryConfig(**kwargs)


def test_bad_track_order_and_identity():
    with pytest.raises(ValueError):
        clean([sample(1, 0), sample(0, 0)])
    with pytest.raises(ValueError):
        clean_track_trajectory(TrackSeries(8, "player", [sample(0, 0)]))
    with pytest.raises(ValueError):
        compute_track_kinematics(clean([sample(0, 0), sample(1, .2)])[::-1])


def test_isolated_import_excludes_cv_and_models():
    code = ("import sys; import backend.data_engine; "
            "assert not ({'torch','cv2','ultralytics','transformers'} & set(sys.modules))")
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("roles,expected", [
    (["player", "goalkeeper", "player"], "player"),
    (["referee", "goalkeeper", "goalkeeper"], "goalkeeper"),
    (["player", "referee", "referee"], "referee"),
    (["referee", "goalkeeper", "player"], "player"),
    (["referee", "goalkeeper"], "goalkeeper"),
])
def test_opt_in_majority_role_and_tie_priority(tmp_path, roles, expected):
    rows = [row(f, point=[f*.04, 2], role=role) for f, role in enumerate(roles)]
    path = write_rows(tmp_path, rows[::-1])
    original = path.read_bytes()
    for kwargs in ({}, {"resolve_role_flicker": False}):
        with pytest.raises(ValueError, match="identity/role"):
            load_tracks_from_jsonl(path, **kwargs)
    series = load_tracks_from_jsonl(path, resolve_role_flicker=True)[7]
    assert series.track_id == 7 and series.role == expected
    assert len(series.samples) == len(rows) and all(s.role == expected for s in series.samples)
    assert [s.frame_id for s in series.samples] == list(range(len(rows)))
    assert [s.pitch_x_m for s in series.samples] == [f*.04 for f in range(len(rows))]
    assert sum(series.role_counts.values()) == len(rows)
    assert path.read_bytes() == original


def test_role_resolution_still_rejects_bad_invariants_and_duplicates(tmp_path):
    rows = [row(0, point=[0, 0]), row(0, point=[0, 0], role="referee")]
    with pytest.raises(ValueError, match="strictly increase"):
        load_tracks_from_jsonl(write_rows(tmp_path, rows), resolve_role_flicker=True)
    with pytest.raises(ValueError, match="null pitch"):
        load_tracks_from_jsonl(write_rows(tmp_path, [row(0, "MISSING", [1, 2])]), resolve_role_flicker=True)


def test_report_direct_raw_role_resolution_and_provenance(tmp_path):
    from backend.visualization import build_match_report
    rows = [row(f, point=[10+f*.04, 20], role=role)
            for f, role in enumerate(["player", "referee", "player", "player"])]
    for r in rows:
        r["calibration"] = {"valid": True, "status": "OK"}
    report = build_match_report(write_rows(tmp_path, rows))
    assert list(report["players"]) == ["7"]
    assert report["players"]["7"]["role"] == "player"
    assert report["players"]["7"]["analytics"]["valid_samples"] == 4
    assert report["summary_meta"]["role_flicker_tracks_count"] == 1
    assert report["summary_meta"]["role_resolution"]["7"]["original_role_counts"] == {"player": 3, "referee": 1}
    assert any("role_flicker_tracks_count=1" in n for n in report["honesty_notes"])
