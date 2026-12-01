"""Synthetic CPU analytics checks; no model/inference or match-stat claims."""
from dataclasses import FrozenInstanceError, fields, replace
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.analytics import (
    aggregate_team_shapes, compute_frame_team_shape,
    compute_player_analytics, compute_player_heatmap,
)
from backend.data_engine import TrackSample, TrackSeries, TrajectoryConfig, clean_track_trajectory


def runner(seconds=1., speed=8., source="OBSERVED"):
    samples = [TrackSample(f, f * .04, 7, "player", 0, 20 + speed * f * .04, 30., source, .9)
               for f in range(round(seconds / .04) + 1)]
    return clean_track_trajectory(TrackSeries(7, "player", samples), TrajectoryConfig(smoothing_alpha=1))


def test_runner_sprint_heatmap_average_and_scope():
    cleaned = runner()
    result = compute_player_analytics(cleaned)
    assert result["sprint_count"] == 1
    assert result["sprint_distance_m"] == pytest.approx(8)
    assert result["total_distance_m"] == pytest.approx(8)
    assert result["mean_speed_mps"] == pytest.approx(8)
    assert result["avg_position_m"] == pytest.approx([24, 30])
    assert np.asarray(result["heatmap_grid"]).shape == (8, 12)
    assert np.sum(result["heatmap_grid"]) == pytest.approx(1)
    assert "observed track window" in result["scope_note"]
    assert "full-match" in result["scope_note"] and "real player identity" in result["scope_note"]


def test_brief_speed_spike_does_not_count_sprint():
    result = compute_player_analytics(runner(.2))
    assert result["sprint_count"] == 0 and result["sprint_distance_m"] == 0


def test_thresholds_inclusive_and_bout_count_not_sample_count():
    result = compute_player_analytics(runner(1., speed=7), min_sprint_duration_s=1.)
    assert result["sprint_count"] == 1 and result["sprint_distance_m"] == pytest.approx(7)
    assert compute_player_analytics(runner(1., speed=6.9))["sprint_count"] == 0


def test_two_sprints_and_explicit_missing_segment_boundary():
    original = runner(.6)
    missing = replace(original[-1], frame_id=16, timestamp_s=.64, pitch_x_m=None, pitch_y_m=None,
                      position_source="MISSING", clean_source="MISSING", clean_x_m=None,
                      clean_y_m=None, speed_mps=None)
    second = [replace(s, frame_id=s.frame_id + 17, timestamp_s=s.timestamp_s + .68)
              for s in runner(.6)]
    result = compute_player_analytics(original + [missing] + second)
    assert result["sprint_count"] == 2 and result["sprint_distance_m"] == pytest.approx(9.6)
    assert result["missing_samples"] == 1


def test_short_bouts_never_merge_across_gap_or_cleaner_reset():
    first = runner(.4)
    second = [replace(s, frame_id=s.frame_id + 25, timestamp_s=s.timestamp_s + 1)
              for s in runner(.4)]
    result = compute_player_analytics(first + second, max_gap_s=2)
    assert result["sprint_count"] == 0  # speed=None retains the cleaner boundary
    assert result["total_distance_m"] == pytest.approx(6.4)


def test_low_speed_interval_splits_sprints():
    cleaned = runner(1.2)
    cleaned[15] = replace(cleaned[15], speed_mps=6)
    result = compute_player_analytics(cleaned)
    assert result["sprint_count"] == 2
    assert result["sprint_distance_m"] == pytest.approx(8 * 1.16)


@pytest.mark.parametrize("kind", ["empty", "missing", "invalid", "outlier"])
def test_no_usable_samples_are_honest_nulls(kind):
    sample = runner(0)[0]
    if kind == "empty":
        cleaned = []
    elif kind == "outlier":
        cleaned = [replace(sample, clean_source="INVALID", is_outlier=True, clean_x_m=None, clean_y_m=None)]
    else:
        cleaned = [replace(sample, position_source=kind.upper(), pitch_x_m=None, pitch_y_m=None,
                           clean_source=kind.upper(), clean_x_m=None, clean_y_m=None)]
    result = compute_player_analytics(cleaned)
    assert result["sprint_count"] == 0
    for key in ("total_distance_m", "mean_speed_mps", "max_speed_mps", "sprint_distance_m",
                "avg_position_m", "heatmap_grid"):
        assert result[key] is None


def test_single_usable_point_has_occupancy_but_no_motion_metrics():
    result = compute_player_analytics(runner(0))
    assert result["total_distance_m"] is None and result["sprint_distance_m"] is None
    assert result["avg_position_m"] == [20., 30.]
    assert np.sum(result["heatmap_grid"]) == 1


def test_heatmap_clamps_boundaries_has_yx_orientation_and_drops_nonfinite():
    sample = runner(0)[0]
    cleaned = [replace(sample, clean_x_m=x, clean_y_m=y)
               for x, y in [(-3, -2), (130, 80), (60, 35), (np.nan, 2), (3, np.inf)]]
    histogram = np.asarray(compute_player_heatmap(cleaned, grid_xy=(4, 2)))
    expected = np.zeros((2, 4)); expected[0, 0] = expected[1, 3] = expected[1, 2] = 1 / 3
    np.testing.assert_allclose(histogram, expected)
    assert cleaned[0].clean_x_m == -3  # binning did not alter coordinates


def test_estimated_evidence_is_usable_without_becoming_observed():
    result = compute_player_analytics(runner(source="ESTIMATED"))
    assert result["estimated_samples"] == 26 and result["sprint_count"] == 1


RECTANGLE = np.array([[20., 10.], [40., 10.], [40., 40.], [20., 40.]])


def test_rectangle_exact_geometry_and_frozen_shape():
    shape = compute_frame_team_shape(RECTANGLE)
    assert shape.valid and shape.player_count == 4
    assert shape.centroid_m == (30., 25.)
    assert shape.length_m == 20 and shape.width_m == 30
    assert shape.convex_hull_area_m2 == 600
    assert shape.compactness_m == pytest.approx(np.hypot(10, 15))
    assert (shape.min_x_m, shape.max_x_m) == (20, 40)
    with pytest.raises(FrozenInstanceError):
        shape.width_m = 0


def test_partial_visibility_filters_nonfinite_and_nulls_all_geometry():
    positions = np.vstack((RECTANGLE[:3], [np.nan, 5], [3, np.inf]))
    shape = compute_frame_team_shape(positions)
    assert not shape.valid and shape.player_count == 3
    assert all(getattr(shape, f.name) is None for f in fields(shape)
               if f.name not in ("valid", "player_count"))
    assert compute_frame_team_shape(np.vstack((RECTANGLE, [np.nan, 1]))).player_count == 4


def test_hull_unsorted_interior_duplicate_points_and_translation():
    points = np.vstack((RECTANGLE[[2, 0, 3, 1]], [30, 25], [20, 10]))
    assert compute_frame_team_shape(points).convex_hull_area_m2 == 600
    assert compute_frame_team_shape(points + [1e6, -1e6]).convex_hull_area_m2 == 600
    assert compute_frame_team_shape(RECTANGLE * 2).convex_hull_area_m2 == 2400


@pytest.mark.parametrize("points", [np.array([[0., 0], [1, 1], [2, 2], [3, 3]]), np.ones((4, 2))])
def test_collinear_and_coincident_hulls_have_real_zero_area(points):
    shape = compute_frame_team_shape(points)
    assert shape.valid and shape.convex_hull_area_m2 == 0


def test_aggregate_uses_only_valid_frames_exact_stats_and_visibility():
    shapes = [compute_frame_team_shape(RECTANGLE), compute_frame_team_shape(RECTANGLE * 2),
              compute_frame_team_shape(RECTANGLE[:3])]
    result = aggregate_team_shapes(shapes)
    assert result["total_frames"] == 3 and result["valid_frames"] == 2
    assert result["valid_frame_rate_pct"] == pytest.approx(200 / 3)
    for metric, expected in [("width_m", 45), ("length_m", 30), ("convex_hull_area_m2", 1500),
                             ("compactness_m", 1.5 * np.hypot(10, 15))]:
        assert result["mean_" + metric] == pytest.approx(expected)
        assert result["median_" + metric] == pytest.approx(expected)
    assert "in-frame" in result["visibility_note"] and "formation" in result["visibility_note"]


@pytest.mark.parametrize("shapes", [[], [compute_frame_team_shape([])]])
def test_empty_or_all_invalid_aggregate_has_null_geometry(shapes):
    result = aggregate_team_shapes(shapes)
    assert result["valid_frames"] == 0
    assert result["valid_frame_rate_pct"] == (0 if shapes else None)
    assert all(v is None for k, v in result.items() if k.startswith(("mean_", "median_")))


@pytest.mark.parametrize("grid", [(0, 8), (12, -1), (2.5, 8), (True, 8)])
def test_bad_heatmap_grid(grid):
    with pytest.raises(ValueError):
        compute_player_heatmap([], grid_xy=grid)


def test_invalid_configs_and_shape_inputs():
    with pytest.raises(ValueError):
        compute_player_heatmap([], pitch_length_m=0)
    for kwargs in (dict(sprint_speed_mps=0), dict(min_sprint_duration_s=-1), dict(max_gap_s=np.nan)):
        with pytest.raises(ValueError):
            compute_player_analytics([], **kwargs)
    with pytest.raises(ValueError):
        compute_frame_team_shape([1, 2])
    with pytest.raises(ValueError):
        compute_frame_team_shape(RECTANGLE, min_players=0)
    with pytest.raises(ValueError):
        aggregate_team_shapes([replace(compute_frame_team_shape(RECTANGLE), width_m=None)])


def test_fresh_import_is_cpu_only_without_cv_scipy_or_models():
    code = ("import sys; import backend.analytics; "
            "assert not ({'torch','cv2','scipy','ultralytics','transformers'} & set(sys.modules))")
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            cwd=Path(__file__).resolve().parents[1],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
