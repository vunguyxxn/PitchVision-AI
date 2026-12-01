"""Synthetic NumPy CPU unit tests; no inference, video or GPU execution."""
from dataclasses import FrozenInstanceError
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from backend.cv.ball import (
    BallROI, BallTrackerConfig, BallTrackState, RobustBallTracker,
    compute_ball_roi, crop_roi, roi_to_full_frame,
)


def box(x, y, size=8):
    return np.array([[x - size / 2, y - size / 2, x + size / 2, y + size / 2]], dtype=float)


@pytest.mark.parametrize("center,expected", [
    ((960, 540), (640, 220, 1280, 860)),
    ((0, 540), (0, 220, 640, 860)),
    ((1920, 540), (1280, 220, 1920, 860)),
    ((960, 0), (640, 0, 1280, 640)),
    ((960, 1080), (640, 440, 1280, 1080)),
    ((0, 0), (0, 0, 640, 640)),
    ((1920, 0), (1280, 0, 1920, 640)),
    ((0, 1080), (0, 440, 640, 1080)),
    ((1920, 1080), (1280, 440, 1920, 1080)),
    ((-1000, 5000), (0, 440, 640, 1080)),
])
def test_roi_center_edges_corners(center, expected):
    assert compute_ball_roi(center, (1920, 1080)) == BallROI(*expected)


@pytest.mark.parametrize("frame,expected", [
    ((100, 80), BallROI(0, 0, 100, 80)),
    ((1920, 100), BallROI(180, 0, 820, 100)),
    ((100, 1080), BallROI(0, 180, 100, 820)),
    ((1, 1), BallROI(0, 0, 1, 1)),
])
def test_tiny_frame_and_one_small_dimension(frame, expected):
    assert compute_ball_roi((500, 500), frame) == expected


def test_roi_odd_size_fractional_center_and_frozen():
    roi = compute_ball_roi((100.5, 200.5), (1000, 1000), roi_size=101)
    assert roi == BallROI(50, 150, 151, 251)
    with pytest.raises(FrozenInstanceError):
        roi.x1 = 0


def test_roi_local_full_roundtrip_and_copy():
    roi = BallROI(100, 200, 740, 840)
    local = np.array([[0, 0, 8, 10], [500, 510, 600, 620]], dtype=np.int32)
    original = local.copy()
    full = roi_to_full_frame(local, roi)
    np.testing.assert_array_equal(full, [[100, 200, 108, 210], [600, 710, 700, 820]])
    np.testing.assert_array_equal(full - [roi.x1, roi.y1, roi.x1, roi.y1], local)
    full[0, 0] = -1
    np.testing.assert_array_equal(local, original)
    assert full.dtype == np.float64
    assert roi_to_full_frame([], roi).shape == (0, 4)


def test_crop_independent_and_preserves_pixels():
    image = np.arange(80 * 100 * 3, dtype=np.uint8).reshape(80, 100, 3)
    roi = BallROI(10, 20, 40, 60)
    cropped = crop_roi(image, roi)
    np.testing.assert_array_equal(cropped, image[20:60, 10:40])
    assert not np.shares_memory(cropped, image)
    cropped[:] = 0
    assert image[20:60, 10:40].any()
    np.testing.assert_array_equal(crop_roi(image[:, :, 0], roi), image[20:60, 10:40, 0])


@pytest.mark.parametrize("center,frame,size", [
    ((np.nan, 0), (1920, 1080), 640), ((0, np.inf), (1920, 1080), 640),
    ((0, 0, 0), (1920, 1080), 640), ((0, 0), (0, 1080), 640),
    ((0, 0), (100.5, 100), 640), ((0, 0), (100, 100), 0),
])
def test_bad_roi_inputs(center, frame, size):
    with pytest.raises(ValueError):
        compute_ball_roi(center, frame, size)


def test_bad_manual_roi_and_array_shapes():
    for bounds in [(-1, 0, 10, 10), (10, 0, 10, 10), (0.5, 0, 10, 10)]:
        with pytest.raises(ValueError):
            BallROI(*bounds)
    with pytest.raises(ValueError):
        crop_roi(np.zeros((10, 10)), BallROI(0, 0, 11, 10))
    with pytest.raises(ValueError):
        crop_roi(np.zeros(10), BallROI(0, 0, 5, 5))
    with pytest.raises(ValueError):
        roi_to_full_frame(np.zeros((2, 2)), BallROI(0, 0, 5, 5))


def test_linear_pass_default_ema_velocity():
    tracker = RobustBallTracker()
    for frame in range(25):
        truth = np.array([200 + 10 * frame, 300 + 4 * frame])
        state = tracker.update(frame, box(*truth), [0.85])
        assert state.detected and state.source == "OBSERVED" and state.missed_frames == 0
        assert state.use_roi and state.bbox_xyxy is not None
        np.testing.assert_allclose(state.pixel_position, truth)
    np.testing.assert_allclose(state.velocity_px_per_frame, [10, 4], atol=1e-6)
    with pytest.raises(FrozenInstanceError):
        state.detected = False


def test_curved_pass_tracks_measured_centers_and_velocity():
    tracker = RobustBallTracker()
    positions = []
    for frame in range(30):
        truth = [200 + frame * 7, 250 + 0.4 * frame**2]
        positions.append(truth)
        state = tracker.update(frame, box(*truth), [0.9])
        assert state.source == "OBSERVED"
        np.testing.assert_allclose(state.pixel_position, truth)
    # EMA follows changing velocity with bounded lag on this accelerating pass.
    np.testing.assert_allclose(state.velocity_px_per_frame,
                               np.array(positions[-1]) - positions[-2], atol=0.6)


def test_initialization_highest_confidence_and_optional_confidences():
    tracker = RobustBallTracker()
    assert tracker.suggest_roi((1920, 1080)) is None
    boxes = np.vstack((box(100, 100), box(700, 300)))
    state = tracker.update(0, boxes, [0.4, 0.95])
    assert state.pixel_position == (700, 300) and state.confidence == 0.95
    tracker.reset()
    state = tracker.update(0, boxes)
    assert state.pixel_position == (100, 100) and state.confidence is None
    state = tracker.update(1, [])
    assert state.source == "ESTIMATED" and state.confidence is None


def test_confidence_nonfinite_invalid_box_filtering():
    tracker = RobustBallTracker()
    boxes = np.vstack((box(100, 100), box(200, 200), [0, 0, 0, 8],
                       [20, 20, 10, 30], [-2, 0, 4, 8], [0, 0, np.inf, 8],
                       box(600, 600), box(700, 700), box(800, 800)))
    state = tracker.update(0, boxes, [0.1, 0.25, 0.9, 0.9, 0.9, 0.9, np.nan, 1.1, -0.2])
    assert state.source == "OBSERVED" and state.pixel_position == (200, 200)
    assert state.confidence == 0.25


def test_far_high_confidence_white_sock_rejected():
    tracker = RobustBallTracker()
    for frame in range(10):
        tracker.update(frame, box(200 + 10 * frame, 200), [0.8])
    state = tracker.update(10, np.vstack((box(300, 200), box(600, 200))), [0.4, 0.99])
    assert state.detected and state.pixel_position == (300, 200) and state.confidence == 0.4
    # Only the far false positive remains: must coast, never call it detected.
    state = tracker.update(11, box(610, 200), [0.999])
    assert state.source == "ESTIMATED" and not state.detected and state.bbox_xyxy is None
    assert state.pixel_position[0] < 320


def test_gate_distance_then_confidence_tiebreak():
    tracker = RobustBallTracker()
    tracker.update(0, box(500, 300), [0.7])
    state = tracker.update(1, np.vstack((box(510, 300), box(490, 300))), [0.4, 0.9])
    assert state.pixel_position == (490, 300)
    tracker.reset()
    tracker.update(0, box(500, 300), [0.7])
    state = tracker.update(1, np.vstack((box(501, 300), box(520, 300))), [0.3, 0.99])
    assert state.pixel_position == (501, 300)


def test_exact_gate_boundary_and_expansion():
    tracker = RobustBallTracker(BallTrackerConfig(max_gate_px=10))
    tracker.update(0, box(100, 100), [0.9])
    assert tracker.update(1, box(110, 100), [0.9]).detected  # inclusive boundary
    tracker.reset()
    tracker.update(0, box(100, 100), [0.9])
    assert not tracker.update(1, box(110.1, 100), [0.9]).detected
    # One missed frame expands the gate to 15 px.
    assert tracker.update(2, box(114, 100), [0.9]).detected


def test_three_frame_occlusion_and_reacquisition():
    tracker = RobustBallTracker(BallTrackerConfig(ema_vel_alpha=1))
    tracker.update(0, box(200, 300), [0.9])
    observed = tracker.update(1, box(210, 304), [0.9])
    expected = np.array(observed.pixel_position)
    velocity = np.array([10., 4.])
    confidence = observed.confidence
    for frame in range(2, 5):
        expected += velocity
        velocity *= 0.9
        state = tracker.update(frame, [], [])
        assert state.source == "ESTIMATED" and not state.detected
        assert state.bbox_xyxy is None and state.use_roi and state.missed_frames == frame - 1
        assert 0 < state.confidence < confidence
        confidence = state.confidence
        np.testing.assert_allclose(state.pixel_position, expected)
        np.testing.assert_allclose(state.velocity_px_per_frame, velocity)
    state = tracker.update(5, box(250, 320), [0.95])
    assert state.source == "OBSERVED" and state.detected and state.missed_frames == 0
    np.testing.assert_allclose(state.velocity_px_per_frame, [10, 4])


def test_coast_cap_lost_no_stale_roi_and_full_frame_reacquisition():
    tracker = RobustBallTracker()
    tracker.update(0, box(200, 300), [0.9])
    for frame in range(1, 7):
        state = tracker.update(frame, [])
        if frame <= 5:
            assert state.source == "ESTIMATED" and state.use_roi
            assert tracker.suggest_roi((1920, 1080)) is not None
        else:
            assert state == BallTrackState(False, "MISSING", None, None, None, None, 6, False)
            assert tracker.suggest_roi((1920, 1080)) is None
    assert tracker.update(7, []).source == "MISSING"
    # A full-frame observation outside the former gate can initialize afresh.
    state = tracker.update(8, np.vstack((box(1200, 700), box(1500, 800))), [0.7, 0.95])
    assert state.source == "OBSERVED" and state.pixel_position == (1500, 800)
    assert state.velocity_px_per_frame == (0, 0) and state.missed_frames == 0


@pytest.mark.parametrize("damping", [0, 0.9, 1])
def test_frame_gaps_count_elapsed_time_and_coast_damping(damping):
    tracker = RobustBallTracker(BallTrackerConfig(ema_vel_alpha=1, velocity_damping=damping))
    tracker.update(0, box(200, 200), [0.8])
    tracker.update(2, box(220, 200), [0.8])
    state = tracker.update(5, [])
    assert state.missed_frames == 3 and state.source == "ESTIMATED"
    expected_x = 220 + 10 * sum(damping**k for k in range(3))
    assert state.pixel_position[0] == pytest.approx(expected_x)
    assert state.velocity_px_per_frame[0] == pytest.approx(10 * damping**3)
    assert state.confidence == pytest.approx(0.8 * 0.8**3)
    assert tracker.update(8, []).source == "MISSING"


def test_large_frame_gap_expires_prior_before_matching():
    tracker = RobustBallTracker()
    tracker.update(0, box(100, 100), [0.9])
    state = tracker.update(10, box(1400, 700), [0.8])
    assert state.source == "OBSERVED" and state.pixel_position == (1400, 700)
    assert state.velocity_px_per_frame == (0, 0)


def test_roi_uses_next_prediction_without_mutation():
    tracker = RobustBallTracker(BallTrackerConfig(ema_vel_alpha=1, roi_size=100))
    tracker.update(0, box(500, 400), [0.9])
    tracker.update(1, box(520, 410), [0.9])
    expected = compute_ball_roi((540, 420), (1920, 1080), 100)
    assert tracker.suggest_roi((1920, 1080)) == expected
    assert tracker.suggest_roi((1920, 1080)) == expected
    assert tracker.update(2, box(540, 420), [0.9]).pixel_position == (540, 420)


def test_scene_cut_reset_clears_motion_and_frame_order():
    tracker = RobustBallTracker()
    tracker.update(100, box(100, 100), [0.9])
    tracker.reset()
    assert tracker.suggest_roi((1920, 1080)) is None
    state = tracker.update(0, box(1500, 900), [0.8])
    assert state.detected and state.velocity_px_per_frame == (0, 0)


def test_roi_detection_mapping_into_tracker_without_input_mutation():
    tracker = RobustBallTracker(BallTrackerConfig(ema_vel_alpha=1))
    tracker.update(0, box(900, 500), [0.8])
    tracker.update(1, box(920, 510), [0.8])
    roi = tracker.suggest_roi((1920, 1080))
    truth_box = box(940, 520)
    local_boxes = truth_box - [roi.x1, roi.y1, roi.x1, roi.y1]
    original_local = local_boxes.copy()
    full_boxes = roi_to_full_frame(local_boxes, roi)
    scores = np.array([0.9])
    state = tracker.update(2, full_boxes, scores)
    assert state.detected and state.pixel_position == (940, 520)
    np.testing.assert_array_equal(local_boxes, original_local)
    np.testing.assert_array_equal(full_boxes, truth_box)
    full_boxes[:] = 0
    scores[:] = 0
    assert state.bbox_xyxy == tuple(truth_box[0]) and state.confidence == 0.9


def test_motion_prediction_selects_moving_ball_over_old_position_sock():
    tracker = RobustBallTracker(BallTrackerConfig(ema_vel_alpha=1, max_gate_px=25))
    tracker.update(0, box(400, 300), [0.8])
    tracker.update(1, box(420, 300), [0.8])
    state = tracker.update(2, np.vstack((box(420, 300), box(440, 300))), [0.99, 0.3])
    assert state.detected and state.pixel_position == (440, 300)


def test_invalid_shapes_and_frame_ids_are_atomic():
    tracker = RobustBallTracker()
    tracker.update(5, box(100, 100), [0.9])
    for frame, boxes, confidences in [
        (5, box(100, 100), None), (4, [], None), (-1, [], None),
        (6.5, [], None), (True, [], None),
        (6, np.zeros((2, 2)), None), (6, box(100, 100), []),
        (6, box(100, 100), [[0.9]]),
    ]:
        with pytest.raises(ValueError):
            tracker.update(frame, boxes, confidences)
    state = tracker.update(6, box(110, 100), [0.9])
    assert state.detected and state.missed_frames == 0


def test_initial_missing_zero_coast_and_numpy_frame_id():
    tracker = RobustBallTracker(BallTrackerConfig(max_coast_frames=0))
    state = tracker.update(np.int64(0), [])
    assert state.source == "MISSING" and not state.use_roi and state.pixel_position is None
    tracker.update(1, box(100, 100), [0.9])
    assert tracker.update(2, []).source == "MISSING"


@pytest.mark.parametrize("kwargs", [
    dict(max_gate_px=0), dict(max_gate_px=np.inf), dict(min_confidence=-0.1),
    dict(max_coast_frames=-1), dict(max_coast_frames=1.5),
    dict(velocity_damping=-0.1), dict(velocity_damping=1.1),
    dict(ema_vel_alpha=0), dict(ema_vel_alpha=np.nan), dict(roi_size=0),
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        BallTrackerConfig(**kwargs)


def test_import_is_numpy_and_stdlib_only():
    root = Path(__file__).resolve().parents[1]
    code = ("import sys; import backend.cv.ball; "
            "assert not ({'torch', 'ultralytics', 'transformers', 'cv2', 'sports.common.ball'} & set(sys.modules)); "
            "print('CPU-only ball import: PASS')")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=root,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "CPU-only ball import: PASS" in result.stdout


def test_static_false_positive_unlocks_after_max_static_frames():
    tracker = RobustBallTracker(BallTrackerConfig(max_static_frames=5, static_radius_px=4.0))
    # 4 consecutive static frames stay OBSERVED
    for f in range(4):
        st = tracker.update(f, box(400.0 + (f % 2), 300.0), [0.9])
        assert st.detected and st.source == "OBSERVED" and st.use_roi
    # 5th consecutive static frame within 4 px unlocks ROI and resets to MISSING
    st_unlock = tracker.update(4, box(401.0, 301.0), [0.9])
    assert not st_unlock.detected and st_unlock.source == "MISSING" and not st_unlock.use_roi
    assert tracker.suggest_roi((1920, 1080)) is None

    # Moving ball never triggers static unlock
    tracker.reset()
    for f in range(10):
        st = tracker.update(f, box(200.0 + f * 12.0, 300.0), [0.9])
        assert st.detected and st.source == "OBSERVED" and st.use_roi
