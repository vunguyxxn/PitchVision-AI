"""Synthetic CPU tests; proximity events are not verified real-match actions."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.analytics import (
    BallEvent, FramePossession, PlayerFramePos, build_passing_network,
    compute_team_lines, compute_voronoi_space_control, detect_ball_events,
    estimate_frame_possession, summarize_possession,
)


def test_symmetric_voronoi_ties_and_orientation():
    left = np.array([[20, 10], [20, 34], [20, 58]])
    right = left + [65, 0]
    result = compute_voronoi_space_control(left, right)
    assert result.valid and result.team0_share == pytest.approx(.5)
    assert result.team1_share == pytest.approx(.5)
    grid = np.array(result.grid_owner)
    assert grid.shape == (14, 21)
    assert np.all(grid[:, :10] == 0) and np.all(grid[:, 10] == -1) and np.all(grid[:, 11:] == 1)
    assert "Voronoi partition" in result.method_note and "not velocity-based Pitch Control" in result.method_note


def test_voronoi_identical_teams_and_visibility_filter():
    points = np.array([[10, 10], [20, 20], [30, 30]])
    result = compute_voronoi_space_control(points, points)
    assert result.team0_share == result.team1_share == .5
    assert np.all(np.array(result.grid_owner) == -1)
    invalid = compute_voronoi_space_control(np.vstack((points[:2], [np.nan, 1])), points)
    assert not invalid.valid and invalid.team0_count == 2
    assert invalid.team0_share is invalid.team1_share is invalid.grid_owner is None


@pytest.mark.parametrize("direction,expected", [(1, [3, 15, 27]), (-1, [27, 15, 3])])
def test_team_lines_direction(direction, expected):
    result = compute_team_lines([[0, 0], [10, 10], [20, 20], [30, 30]], direction)
    assert result.valid and result.player_count == 4
    assert [result.defensive_line_x_m, result.midfield_x_m, result.attacking_line_x_m] == pytest.approx(expected)
    assert result.block_depth_m == 24
    assert "no full-team formation" in result.visibility_note


def test_lines_partial_visibility():
    result = compute_team_lines([[0, 0], [10, 1], [20, 2], [np.inf, 3]])
    assert not result.valid and result.player_count == 3
    assert result.defensive_line_x_m is result.midfield_x_m is result.attacking_line_x_m is result.block_depth_m is None


@pytest.mark.parametrize("ball", [None, (np.nan, 0), (0, np.inf)])
def test_unknown_ball(ball):
    result = estimate_frame_possession(0, 0, ball, [PlayerFramePos(1, 0, 0, 0)])
    assert result.status == "UNKNOWN" and result.ball_position_m is None


def test_possession_control_free_contested_and_unassigned():
    p = PlayerFramePos(1, 0, 1, 0)
    assert estimate_frame_possession(0, 0, (0, 0), [p]).status == "CONTROLLED"
    assert estimate_frame_possession(0, 0, (0, 0), [replace(p, x_m=3)]).status == "FREE_BALL"
    assert estimate_frame_possession(0, 0, (0, 0), [replace(p, team_id=None)]).track_id is None
    contested = estimate_frame_possession(0, 0, (0, 0), [p, PlayerFramePos(2, 1, 1.8, 0)])
    assert contested.status == "CONTESTED" and contested.track_id is contested.team_id is None
    # Same-team proximity is not opponent pressure.
    assert estimate_frame_possession(0, 0, (0, 0), [p, PlayerFramePos(2, 0, 1.1, 0)]).status == "CONTROLLED"
    # Exact control boundary and opponent margin boundary are inclusive.
    assert estimate_frame_possession(0, 0, (0, 0), [replace(p, x_m=2.5)]).status == "CONTROLLED"
    assert estimate_frame_possession(0, 0, (0, 0), [replace(p, x_m=2.5), PlayerFramePos(2, 1, 3.3, 0)]).status == "CONTESTED"


def test_nonfinite_players_and_deterministic_same_team_tie():
    players = [PlayerFramePos(4, 0, np.nan, 0), PlayerFramePos(3, None, 0, 0),
               PlayerFramePos(2, 0, 1, 0), PlayerFramePos(1, 0, -1, 0)]
    assert estimate_frame_possession(0, 0, (0, 0), players).track_id == 1
    assert estimate_frame_possession(0, 0, (0, 0), []).status == "FREE_BALL"


def possession(frame, status="CONTROLLED", track=1, team=0, xy=(0., 0.), time=None):
    return FramePossession(frame, frame * .1 if time is None else time, status,
                           track if status == "CONTROLLED" else None,
                           team if status == "CONTROLLED" else None,
                           .5 if status == "CONTROLLED" else None,
                           None if status == "UNKNOWN" else xy)


def spells(team=0, flight_status="FREE_BALL", reception=13):
    return ([possession(f) for f in range(4)] +
            [possession(f, flight_status, xy=(f, 0)) for f in range(4, reception)] +
            [possession(f, track=2, team=team, xy=(10., 0.)) for f in range(reception, reception + 4)])


@pytest.mark.parametrize("team,kind,owner", [(0, "PASS", 0), (1, "TURNOVER", 1)])
def test_clean_pass_turnover_exact_bounds_coordinates_notes(team, kind, owner):
    events = detect_ball_events(spells(team))
    assert len(events) == 1
    event = events[0]
    assert event.event_type == kind and event.team_id == owner
    assert (event.start_frame, event.end_frame) == (3, 13)
    assert (event.start_time_s, event.end_time_s) == pytest.approx((.3, 1.3))
    assert (event.from_track_id, event.to_track_id) == (1, 2)
    assert event.distance_m == 10 and event.release_position_m == (0, 0) and event.reception_position_m == (10, 0)
    assert 0 < event.confidence < 1
    assert "Candidate" in event.scope_note and "not a calibrated" in event.confidence_note


def test_noisy_touch_ignored_and_same_player_no_event():
    frames = spells()
    frames[7] = possession(7, track=99, team=1)
    event = detect_ball_events(frames)[0]
    assert (event.from_track_id, event.to_track_id) == (1, 2)
    frames = [replace(f, track_id=1) if f.status == "CONTROLLED" else f for f in spells()]
    assert detect_ball_events(frames) == []


def test_unknown_and_unrecorded_frames_are_event_barriers():
    frames = spells()
    frames[8] = possession(8, "UNKNOWN")
    assert detect_ball_events(frames) == []
    assert detect_ball_events(spells()[:8] + spells()[9:]) == []
    assert detect_ball_events(spells(flight_status="UNKNOWN")) == []


def test_gap_limit_and_hold_thresholds():
    assert detect_ball_events(spells(reception=34)) == []  # release .3 -> reception 3.4
    assert len(detect_ball_events(spells(reception=33))) == 1  # exactly 3 seconds
    assert detect_ball_events(spells(), min_hold_frames=5) == []
    assert len(detect_ball_events(spells(flight_status="CONTESTED"))) == 1


def test_unknown_breaks_hold_not_just_transfer():
    frames = [possession(0), possession(1), possession(2, "UNKNOWN"), possession(3),
              possession(4, track=2), possession(5, track=2), possession(6, track=2)]
    assert detect_ball_events(frames) == []


def test_summary_exact_counts_and_null_denominators():
    frames = [possession(0), possession(1, track=2, team=1), possession(2, "CONTESTED"),
              possession(3, "FREE_BALL"), possession(4, "UNKNOWN")]
    result = summarize_possession(frames)
    assert result["total_frames"] == 5 and result["controlled_frames"] == 2
    assert result["team0_frames"] == result["team1_frames"] == 1
    assert result["team0_share_of_controlled_pct"] == result["team1_share_of_controlled_pct"] == 50
    assert result["known_ball_rate_pct"] == 80
    assert result["contested_frames"] == result["free_ball_frames"] == result["unknown_frames"] == 1
    assert summarize_possession([])["known_ball_rate_pct"] is None
    assert summarize_possession([possession(0, "UNKNOWN")])["team0_share_of_controlled_pct"] is None


def event(sender=1, receiver=2, team=0, distance=10):
    return BallEvent("PASS", 3, 13, .3, 1.3, sender, receiver, team, team, team, distance, .6)


def test_passing_graph_counts_means_direction_and_unknown_distance():
    turnover = detect_ball_events(spells(team=1))[0]
    result = build_passing_network([event(), event(distance=20), event(2, 1, distance=None),
                                    event(3, 4, team=1), turnover], 0)
    assert result["total_passes"] == 3
    assert result["nodes"] == {1: dict(passes_made=2, passes_received=1), 2: dict(passes_made=1, passes_received=2)}
    assert result["edges"] == [dict(from_track_id=1, to_track_id=2, count=2, mean_distance_m=15),
                                dict(from_track_id=2, to_track_id=1, count=1, mean_distance_m=None)]
    assert "not real player identities" in result["scope_note"]
    assert build_passing_network([], 1)["nodes"] == {}


@pytest.mark.parametrize("kwargs", [dict(grid_xy=(0, 14)), dict(pitch_length_m=np.nan),
                                   dict(min_players_per_team=0)])
def test_bad_voronoi_config(kwargs):
    with pytest.raises(ValueError):
        compute_voronoi_space_control([], [], **kwargs)


def test_invalid_inputs_order_and_duplicate_tracks():
    for direction in (0, True, 1.5):
        with pytest.raises(ValueError):
            compute_team_lines([], direction)
    with pytest.raises(ValueError):
        compute_team_lines([1, 2])
    with pytest.raises(ValueError):
        estimate_frame_possession(0, 0, (0, 0), [PlayerFramePos(1, 0, 0, 0)] * 2)
    for frames in ([possession(0)] * 2, [possession(1), possession(0)]):
        with pytest.raises(ValueError):
            detect_ball_events(frames)
        with pytest.raises(ValueError):
            summarize_possession(frames)
    with pytest.raises(ValueError):
        detect_ball_events([], min_hold_frames=0)
    with pytest.raises(ValueError):
        detect_ball_events([], max_transfer_gap_s=np.inf)
    with pytest.raises(ValueError):
        build_passing_network([], 2)
    with pytest.raises(ValueError):
        FramePossession(0, 0, "CONTROLLED", 1, None, .5, (0, 0))


def test_old_exports_preserved_and_fresh_import_cpu_only():
    code = ("import sys; from backend.analytics import compute_player_analytics, compute_player_heatmap, "
            "TeamFrameShape, compute_frame_team_shape, aggregate_team_shapes, detect_ball_events; "
            "assert not ({'torch','cv2','scipy','ultralytics','transformers'} & set(sys.modules))")
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def transfer(distance, dt, other_team=0):
    first = [possession(f, time=f*.04) for f in range(4)]
    second = [possession(f+4, track=2, team=other_team, xy=(distance, 0), time=.12+dt+f*.04)
              for f in range(4)]
    return first+second


@pytest.mark.parametrize("team", [0, 1])
def test_physical_transfer_teleport_rejected_for_pass_and_turnover(team):
    assert detect_ball_events(transfer(18, .08, team)) == []  # 225 m/s
    assert detect_ball_events(transfer(40.001, 1, team)) == []
    assert len(detect_ball_events(transfer(40, 1, team))) == 1


def test_min_distance_phantom_pass_but_close_tackle_allowed():
    assert detect_ball_events(transfer(.15, .04)) == []
    assert detect_ball_events(transfer(.11, .04)) == []
    assert detect_ball_events(transfer(.14, .04)) == []
    events = detect_ball_events(transfer(.5, .04, 1))
    assert len(events) == 1 and events[0].event_type == "TURNOVER"
    assert events[0].distance_m == .5
    assert len(detect_ball_events(transfer(1.5, .1))) == 1
    assert len(detect_ball_events(transfer(10, 1))) == 1


def test_transfer_gates_configurable_and_rejected_spell_advances_history():
    assert len(detect_ball_events(transfer(18, .08), max_ball_speed_mps=300)) == 1
    assert len(detect_ball_events(transfer(.15, .04), min_pass_distance_m=0)) == 1
    frames = transfer(18, .08)
    frames += [possession(8+f, track=3, xy=(20., 0.), time=1+f*.04) for f in range(4)]
    events = detect_ball_events(frames)
    assert len(events) == 1 and (events[0].from_track_id, events[0].to_track_id) == (2, 3)


@pytest.mark.parametrize("kwargs", [dict(max_ball_speed_mps=0), dict(max_ball_speed_mps=-1),
    dict(max_ball_speed_mps=np.nan), dict(max_ball_speed_mps=np.inf),
    dict(min_pass_distance_m=-1), dict(min_pass_distance_m=np.nan), dict(min_pass_distance_m=np.inf)])
def test_invalid_physical_gate_config(kwargs):
    with pytest.raises(ValueError):
        detect_ball_events([], **kwargs)
