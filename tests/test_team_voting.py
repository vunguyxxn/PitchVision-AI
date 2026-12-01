"""Synthetic CPU tests only: no model imports, inference, video or GPU calls."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.cv.team import (
    FastTeamClassifier, TrackTeamState, TrackTeamVoter, crop_jersey_torso,
    detect_frame_collapse, resolve_goalkeeper_team,
)


@pytest.fixture
def image():
    return np.arange(120 * 160 * 3, dtype=np.uint8).reshape(120, 160, 3)


def test_default_torso_exact_ratios_and_copy(image):
    crop = crop_jersey_torso(image, [20, 10, 120, 110])
    assert crop.shape == (40, 60, 3)
    np.testing.assert_array_equal(crop, image[25:65, 40:100])
    assert not np.shares_memory(crop, image)


def test_crop_configurable_ratios_gray_and_fractional(image):
    crop = crop_jersey_torso(image[:, :, 0], [10.5, 10.5, 110.5, 110.5],
                             x_range=(0.1, 0.9), y_range=(0.2, 0.8))
    np.testing.assert_array_equal(crop, image[30:91, 20:101, 0])


def test_clamp_after_original_box_ratios(image):
    # Original ROI is x=[-20,100], y=[-10,70]; clip only afterwards.
    crop = crop_jersey_torso(image, [-60, -40, 140, 160])
    np.testing.assert_array_equal(crop, image[:70, :100])
    crop = crop_jersey_torso(image, [100, 80, 200, 180])
    np.testing.assert_array_equal(crop, image[95:120, 120:160])


@pytest.mark.parametrize("box", [
    [10, 10, 10, 30], [20, 20, 10, 50], [0, 0, 10, 10],
    [-100, -100, -20, -20], [200, 200, 300, 300],
    [np.nan, 0, 100, 100], [0, 0, np.inf, 100],
])
def test_invalid_offscreen_tiny_boxes(image, box):
    assert crop_jersey_torso(image, box) is None


def test_min_size_and_empty_image(image):
    # 20px-high box produces exactly an 8px-high torso.
    assert crop_jersey_torso(image, [0, 0, 20, 20], min_size=8).shape == (8, 12, 3)
    assert crop_jersey_torso(image, [0, 0, 20, 20], min_size=9) is None
    assert crop_jersey_torso(np.empty((0, 0, 3), np.uint8), [0, 0, 100, 100]) is None


@pytest.mark.parametrize("kwargs", [dict(x_range=(0.8, 0.2)), dict(y_range=(-0.1, 0.5)),
                                   dict(y_range=(0, 1.1)), dict(x_range=(0, np.nan)),
                                   dict(min_size=0), dict(min_size=1.5)])
def test_invalid_crop_config(image, kwargs):
    with pytest.raises(ValueError):
        crop_jersey_torso(image, [0, 0, 100, 100], **kwargs)


def test_bad_crop_shapes(image):
    with pytest.raises(ValueError):
        crop_jersey_torso(image, [0, 1, 2])
    with pytest.raises(ValueError):
        crop_jersey_torso(np.zeros(10), [0, 0, 100, 100])


@pytest.mark.parametrize("votes, expected", [
    ([0] * 14, True), ([1] * 14, True), ([0] * 9 + [1], True),
    ([0] * 8 + [1] * 2, False), ([0] * 7, False),
    ([0] * 7 + [None, -1, 2, np.nan, True, "0", 0.0], False),
    ([0] * 7 + [np.int64(1)], False), ([], False),
])
def test_collapse_boundaries_and_invalid_labels(votes, expected):
    assert detect_frame_collapse(votes) is expected


def test_collapse_custom_threshold():
    assert detect_frame_collapse([0, 0, 0, 1], min_players=4, max_single_cluster_ratio=0.75)
    assert not detect_frame_collapse([0, 0, 0, 1])


def test_collapse_preserves_locked_partial_and_new_tracks():
    voter = TrackTeamVoter(refresh_interval_frames=5)
    tracks = list(range(14))
    balanced = [0] * 7 + [1] * 7
    for frame in range(8):
        voter.update_frame(frame, tracks, balanced)
    voter.update_frame(8, [100], [1])
    before = {track: voter.get_team_status(track) for track in tracks + [100, 101]}
    # Frame-level synthetic recreation of 14/14 collapsed raw predictions.
    result = voter.update_frame(20, tracks + [100, 101], [0] * 16)
    assert all(voter.get_team_status(track) == state for track, state in before.items())
    assert result[7] == 1 and result[100] is None and result[101] is None
    assert voter.needs_classification(7, 20)  # Rejected frame did not postpone refresh.
    voter.update_frame(21, tracks, balanced)
    assert voter.get_team_status(7).vote_count == 9
    assert not voter.needs_classification(7, 21)


def test_low_count_tie_and_majority_threshold():
    voter = TrackTeamVoter(min_votes_for_label=2, min_majority_ratio=0.75)
    assert voter.get_team_status(9) == TrackTeamState(None, False, 0, None)
    assert voter.update_frame(0, [9], [0]) == {9: None}
    assert voter.update_frame(1, [9], [1]) == {9: None}
    assert voter.get_team_status(9).confidence == 0.5
    assert voter.update_frame(2, [9], [0]) == {9: None}
    assert voter.update_frame(3, [9], [0]) == {9: 0}  # exactly 0.75
    tie = TrackTeamVoter(min_votes_for_label=2, min_majority_ratio=0.5)
    tie.update_frame(0, [1], [0])
    assert tie.update_frame(1, [1], [1])[1] is None  # never break a tie arbitrarily


@pytest.mark.parametrize("noise", [[8], [8, 9]])
def test_noisy_flips_do_not_flip_track_team(noise):
    voter = TrackTeamVoter()
    for frame in range(10):
        team = 1 if frame in noise else 0
        result = voter.update_frame(frame, [17], [team])[17]
        if frame >= 2:
            assert result == 0
    state = voter.get_team_status(17)
    assert state.locked and state.confidence >= 0.8 and state.vote_count == 10


def test_call_reduction_on_30_frame_track():
    voter = TrackTeamVoter(refresh_interval_frames=None)
    calls = 0
    for frame in range(30):
        needed = voter.needs_classification(5, frame)
        calls += int(needed)
        result = voter.update_frame(frame, [5], [1 if needed else None])
        if frame >= 2:
            assert result[5] == 1
    assert calls == 8  # 8 accepted classifications instead of 30, 73.3% fewer.
    assert voter.get_team_status(5) == TrackTeamState(1, True, 8, 1.0)


def test_periodic_refresh_boundary_and_failed_retry():
    voter = TrackTeamVoter(refresh_interval_frames=10)
    for frame in range(8):
        voter.update_frame(frame, [3], [0])
    assert not voter.needs_classification(3, 16)
    assert voter.needs_classification(3, 17)
    assert voter.needs_classification(3, 17)  # queries are pure, not requests consumed
    voter.update_frame(17, [3], [None])
    assert voter.needs_classification(3, 18)
    voter.update_frame(18, [3], [0])
    assert not voter.needs_classification(3, 27)
    assert voter.needs_classification(3, 28)


def test_bounded_window_unlocks_and_adapts_on_refresh():
    voter = TrackTeamVoter(window_size=4, min_votes_for_label=2, min_votes_to_lock=4,
                           min_majority_ratio=0.6, lock_majority_ratio=0.75,
                           refresh_interval_frames=1)
    for frame in range(4):
        voter.update_frame(frame, [1], [0])
    assert voter.get_team_status(1).locked
    assert voter.update_frame(4, [1], [1])[1] == 0
    assert voter.update_frame(5, [1], [1])[1] is None
    assert not voter.get_team_status(1).locked
    assert voter.needs_classification(1, 6)
    assert voter.update_frame(6, [1], [1])[1] == 1
    for frame in range(7, 50):
        voter.update_frame(frame, [1], [1])
    assert voter.get_team_status(1) == TrackTeamState(1, True, 4, 1.0)


def test_invalid_predictions_no_votes_no_new_history():
    voter = TrackTeamVoter()
    for frame, invalid in enumerate([None, -1, 2, np.nan, True, "1", 1.0]):
        assert voter.update_frame(frame, [np.int64(1)], [invalid]) == {1: None}
    assert voter.get_team_status(1) == TrackTeamState(None, False, 0, None)
    voter.update_frame(7, [np.int64(1)], [np.int64(1)])
    assert voter.get_team_status(1).vote_count == 1


def test_atomic_input_validation_and_frame_order():
    voter = TrackTeamVoter()
    voter.update_frame(2, [1], [0])
    for frame, tracks, raw in [(3, [1, 1], [0, 0]), (3, [1], []),
                                (3, [1, -2], [0, 1]), (2, [1], [1]), (1, [1], [1])]:
        with pytest.raises(ValueError):
            voter.update_frame(frame, tracks, raw)
        assert voter.get_team_status(1).vote_count == 1
    with pytest.raises(ValueError):
        voter.needs_classification(1, 1)
    voter.update_frame(3, [1], [1])  # Invalid updates did not consume frame 3.
    assert voter.get_team_status(1).vote_count == 2


def test_empty_frames_and_reset():
    voter = TrackTeamVoter()
    voter.update_frame(10, [1, 2], [0, 1])
    assert voter.update_frame(11, [], []) == {}
    voter.reset(1)
    assert voter.get_team_status(1).vote_count == 0
    assert voter.get_team_status(2).vote_count == 1
    voter.reset()
    assert voter.get_team_status(2).vote_count == 0
    voter.update_frame(0, [1], [0])


@pytest.mark.parametrize("kwargs", [
    dict(window_size=0), dict(min_votes_for_label=0), dict(min_votes_to_lock=31),
    dict(min_votes_for_label=9), dict(min_majority_ratio=0.4),
    dict(lock_majority_ratio=0.5), dict(refresh_interval_frames=0),
    dict(collapse_min_players=0), dict(collapse_max_single_cluster_ratio=np.nan),
])
def test_invalid_voter_config(kwargs):
    with pytest.raises(ValueError):
        TrackTeamVoter(**kwargs)


@pytest.mark.parametrize("scale", [1, 100, 0.01])
def test_goalkeeper_clear_separation_and_unit_invariance(scale):
    team0 = np.array([[10, 20], [20, 40]]) * scale
    team1 = np.array([[90, 20], [100, 40]]) * scale
    assert resolve_goalkeeper_team(np.array([5, 30]) * scale, team0, team1) == 0
    assert resolve_goalkeeper_team(np.array([110, 30]) * scale, team0, team1) == 1


@pytest.mark.parametrize("gk,t0,t1", [
    ([50, 30], [[10, 30]], [[90, 30]]),  # midfield tie
    ([50, 30], [[10, 30]], [[94, 30]]),  # advantage only 1.1
    ([0, 0], [], [[1, 1]]), ([0, 0], [[1, 1]], []),
    ([np.nan, 0], [[1, 1]], [[9, 9]]),
    ([0, 0], [[np.inf, 1]], [[9, 9]]),
    ([0, 0], [[0, 0]], [[0, 0]]),
])
def test_goalkeeper_unknown(gk, t0, t1):
    assert resolve_goalkeeper_team(gk, t0, t1) is None


def test_goalkeeper_strict_margin_and_centroid_not_nearest_player():
    assert resolve_goalkeeper_team([0, 0], [[10, 0]], [[11.5, 0]]) is None
    assert resolve_goalkeeper_team([0, 0], [[10, 0]], [[11.6, 0]]) == 0
    assert resolve_goalkeeper_team([0, 0], [[0, 0]], [[1, 0]]) == 0
    # Team 0 has the closest individual but a farther centroid.
    assert resolve_goalkeeper_team([0, 0], [[1, 0], [99, 0]], [[10, 0], [12, 0]]) == 1
    assert resolve_goalkeeper_team([0, 0], [[1, 0], [np.nan, 0]], [[10, 0]]) == 0


def test_goalkeeper_bad_config_and_shapes():
    for margin in [0.9, np.nan, np.inf]:
        with pytest.raises(ValueError):
            resolve_goalkeeper_team([0, 0], [[1, 1]], [[2, 2]], margin_ratio=margin)
    with pytest.raises(ValueError):
        resolve_goalkeeper_team([0, 0, 0], [[1, 1]], [[2, 2]])
    with pytest.raises(ValueError):
        resolve_goalkeeper_team([0, 0], [1, 1], [[2, 2]])


def test_package_import_does_not_load_model_libraries():
    # Fresh interpreter: valid even when a broader suite already imported models.
    root = Path(__file__).resolve().parents[1]
    code = ("import sys; import backend.cv.team; "
            "assert not ({'torch', 'ultralytics', 'transformers', 'sports.common.team'} & set(sys.modules)); "
            "print('CPU package import: PASS; no model libraries loaded')")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=root,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "CPU package import: PASS" in result.stdout


def test_fast_team_classifier_deterministic_pca_kmeans():
    rng = np.random.default_rng(42)
    cluster_a = rng.normal(loc=1.0, scale=0.15, size=(20, 32)).astype(np.float32)
    cluster_b = rng.normal(loc=-1.0, scale=0.15, size=(20, 32)).astype(np.float32)
    # Vary norms to ensure L2 normalization handles magnitude differences cleanly.
    cluster_a *= np.linspace(0.5, 5.0, 20, dtype=np.float32)[:, None]
    embeddings = np.vstack([cluster_a, cluster_b])

    clf1 = FastTeamClassifier(model_path=None, n_components=8)
    clf1.fit_embeddings(embeddings)
    preds1 = clf1.predict_embeddings(embeddings)

    clf2 = FastTeamClassifier(model_path=None, n_components=8)
    clf2.fit_embeddings(embeddings)
    preds2 = clf2.predict_embeddings(embeddings)

    np.testing.assert_array_equal(preds1, preds2)
    assert len(set(preds1[:20])) == 1
    assert len(set(preds1[20:])) == 1
    assert preds1[0] != preds1[20]
    assert clf1.predict_embeddings(np.empty((0, 32), dtype=np.float32)).shape == (0,)
