"""Synthetic CPU geometry/LK tests, NOT real inference or video benchmarks."""
import cv2
import numpy as np
import pytest

from backend.cv.calibration import (
    CalibrationConfig, CalibrationEngine, TemporalHomographyFilter,
    check_non_collinear, compute_reprojection_error_px,
    estimate_homography_ransac, validate_homography,
)
from backend.cv.calibration.validator import pitch_anchors, project


@pytest.fixture
def camera():
    # The 32 reference landmarks, expressed directly without importing upstream
    # or its inference dependencies. These are synthetic camera observations.
    vertices = np.array([
        [0, 0], [0, 1450], [0, 2584], [0, 4416], [0, 5550], [0, 7000],
        [550, 2584], [550, 4416], [1100, 3500], [2015, 1450],
        [2015, 2584], [2015, 4416], [2015, 5550], [6000, 0],
        [6000, 2585], [6000, 4415], [6000, 7000], [9985, 1450],
        [9985, 2584], [9985, 4416], [9985, 5550], [10900, 3500],
        [11450, 2584], [11450, 4416], [12000, 0], [12000, 1450],
        [12000, 2584], [12000, 4416], [12000, 5550], [12000, 7000],
        [5085, 3500], [6915, 3500],
    ], dtype=np.float64)
    pitch_to_image = np.array([[0.12, 0.018, 140], [0.006, 0.105, 110],
                               [0.000008, 0.000012, 1]], dtype=np.float64)
    return vertices, project(pitch_to_image, vertices), pitch_to_image


def test_clean_projective_camera(camera):
    pitch, pixels, forward = camera
    engine = CalibrationEngine()
    result = engine.update(pixels, pitch)
    assert result.valid and result.status == "OK" and result.source == "OBSERVED"
    assert result.homography.dtype == np.float64 and result.homography.shape == (3, 3)
    assert result.num_keypoints == result.num_inliers == 32
    assert result.reproj_err_px_median < 0.5
    players = np.array([[3500, 2300], [8500, 4800]])
    positions, statuses = engine.project_points_m(project(forward, players), result)
    assert statuses == ["OBSERVED"] * 2
    assert np.max(np.linalg.norm(np.array(positions) - players / 100, axis=1)) < 0.05
    assert "not measured" in result.pitch_assumption_note


def test_outliers_ransac_beats_raw_dlt(camera):
    pitch, pixels, forward = camera
    indices = [0, 5, 9, 12, 13, 16, 17, 20, 24, 29]
    pitch, pixels = pitch[indices], pixels[indices].copy()
    pixels[[2, 7]] += [250, 250]
    engine = CalibrationEngine()
    result = engine.update(pixels, pitch)
    assert result.valid and result.num_inliers == 8
    assert result.reproj_err_px_median < 2
    players = np.array([[4500, 2500], [7500, 4200]])
    player_px = project(forward, players)
    positions, _ = engine.project_points_m(player_px, result)
    assert np.max(np.linalg.norm(np.array(positions) - players / 100, axis=1)) < 0.2
    raw, _ = cv2.findHomography(pixels, pitch, method=0)
    assert np.median(np.linalg.norm(project(raw, player_px) / 100 - players / 100, axis=1)) > 1


def test_ransac_uses_true_pixel_threshold(camera, monkeypatch):
    pitch, pixels, _ = camera
    original = cv2.findHomography
    calls = []

    def capture(src, dst, **kwargs):
        calls.append((src.copy(), dst.copy(), kwargs))
        return original(src, dst, **kwargs)

    monkeypatch.setattr(cv2, "findHomography", capture)
    config = CalibrationConfig(ransac_reproj_threshold_px=2.25)
    estimate = estimate_homography_ransac(pixels, pitch, config=config)
    assert estimate.valid
    src, dst, kwargs = calls[0]
    np.testing.assert_array_equal(src, pitch)
    np.testing.assert_array_equal(dst, pixels)
    assert kwargs == dict(method=cv2.RANSAC, ransacReprojThreshold=2.25)


def test_pixel_error_units(camera):
    pitch, pixels, forward = camera
    errors = compute_reprojection_error_px(np.linalg.inv(forward), pixels + [3, 4], pitch)
    np.testing.assert_allclose(errors, 5, atol=1e-9)


def test_confidence_and_invalid_coordinates_filtered(camera):
    pitch, pixels, _ = camera
    pixels = pixels.copy()
    pixels[:3] += 500
    pixels[3] = [np.nan, 20]
    pixels[4] = [0, 20]
    confidence = np.ones(32)
    confidence[:3] = 0.1
    confidence[5] = np.nan
    confidence[6] = 1.1
    result = CalibrationEngine().update(pixels, pitch, confidence)
    assert result.valid and result.num_keypoints == 25
    assert result.reproj_err_px_median < 0.5


def test_collinear_rejected(camera):
    _, _, forward = camera
    pitch = np.array([[6000, y] for y in [0, 1000, 3000, 5000, 7000]])
    result = CalibrationEngine().update(project(forward, pitch), pitch)
    assert not result.valid and result.status == "COLLINEAR_KEYPOINTS"
    assert result.source == "MISSING" and result.homography is None
    assert not check_non_collinear(pitch)
    pitch[:, 0] += np.array([0, 1, -1, 1, 0])
    assert not check_non_collinear(pitch)


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_insufficient_without_frame(camera, count):
    pitch, pixels, _ = camera
    engine = CalibrationEngine()
    result = engine.update(pixels[:count], pitch[:count])
    assert not result.valid and result.status == "INSUFFICIENT_KEYPOINTS"
    assert result.source == "MISSING" and result.homography is None
    assert engine.project_points_m(np.array([[100, 200], [300, 400]]), result) == (
        [None, None], ["MISSING", "MISSING"])


def textured_frame(seed=42):
    rng = np.random.default_rng(seed)
    # Texture is generated and tracked by real OpenCV CPU LK, not mocked flow.
    gray = rng.integers(0, 256, (360, 640), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (5, 5), 0.7)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("resolution", [(640, 360), (1920, 1080)])
def test_real_cpu_lk_recovery_and_strict_cap(camera, resolution):
    pitch, pixels, forward = camera
    engine = CalibrationEngine()
    frame = cv2.resize(textured_frame(), resolution)
    observed = engine.update(pixels, pitch, frame_bgr=frame)
    previous_confidence = observed.confidence
    players = np.array([[3000, 2300], [5000, 3500]])
    for gap in range(1, 7):
        pan = np.array([[1., 0., 15 * gap], [0., 1., 5 * gap], [0., 0., 1.]])
        current = cv2.warpPerspective(frame, pan, resolution)
        result = engine.update(np.empty((0, 2)), np.empty((0, 2)), frame_bgr=current)
        if gap <= 5:
            assert result.valid and result.status == "RECOVERED_FLOW"
            assert result.source == "ESTIMATED"
            assert 0 < result.confidence < previous_confidence
            assert result.reproj_err_px_median is None and result.num_inliers == 0
            previous_confidence = result.confidence
            positions, sources = engine.project_points_m(project(pan @ forward, players), result)
            assert sources == ["ESTIMATED", "ESTIMATED"]
            assert np.max(np.linalg.norm(np.array(positions) - players / 100, axis=1)) < 0.2
        else:
            assert not result.valid and result.status == "RECOVERY_EXHAUSTED"
            assert result.source == "MISSING" and result.homography is None
            assert engine.temporal.last_homography is None
            assert engine.project_points_m([[100, 100]], result) == ([None], ["MISSING"])
    # No resurrection after cap without a fresh observed calibration.
    result = engine.update([], [], frame_bgr=frame)
    assert not result.valid and result.homography is None
    result = engine.update(pixels, pitch, frame_bgr=frame)
    assert result.source == "OBSERVED" and engine.temporal.gap_count == 0


@pytest.mark.parametrize("cut", ["black", "unrelated", "size", "no_frame"])
def test_scene_cut_or_flow_failure_clears_history(camera, cut):
    pitch, pixels, _ = camera
    engine = CalibrationEngine()
    engine.update(pixels, pitch, frame_bgr=textured_frame())
    current = {"black": np.zeros((360, 640, 3), np.uint8),
               "unrelated": textured_frame(19),
               "size": np.zeros((100, 100, 3), np.uint8), "no_frame": None}[cut]
    result = engine.update([], [], frame_bgr=current)
    assert not result.valid and result.source == "MISSING" and result.homography is None
    assert engine.temporal.last_gray is None
    result = engine.update([], [], frame_bgr=textured_frame())
    assert not result.valid


def test_observed_jump_resets_smoothing(camera):
    pitch, pixels, forward = camera
    engine = CalibrationEngine()
    engine.update(pixels, pitch, frame_bgr=textured_frame())
    # ~10 m shift: exceeds max_temporal_jump_cm (5 m) to reset smoothing,
    # while remaining below max_camera_center_jump_m (15 m) teleport guard.
    pan = np.array([[1, 0, 120], [0, 1, 20], [0, 0, 1.]])
    new_pixels = project(pan @ forward, pitch)
    result = engine.update(new_pixels, pitch)
    assert result.valid and result.source == "OBSERVED"
    assert result.reproj_err_px_median < 0.5
    np.testing.assert_allclose(project(result.homography, new_pixels), pitch, atol=0.02)
    assert engine.temporal.last_gray is None


def test_camera_center_teleport_rejected_and_lk_fallback(camera):
    pitch, pixels, forward = camera
    frame0 = textured_frame()
    engine = CalibrationEngine(CalibrationConfig(max_camera_center_jump_m=15.0))
    obs = engine.update(pixels, pitch, frame_bgr=frame0)
    assert obs.valid and obs.source == "OBSERVED"

    # Sudden >40 m camera-center teleport (e.g. left<->right box flip) on continuous frame:
    # must reject the flipped H and recover via LK optical flow on the true continuous frame!
    teleport = np.array([[1, 0, 600], [0, 1, 80], [0, 0, 1.]])
    flipped_pixels = project(teleport @ forward, pitch)
    small_pan = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    frame1 = cv2.warpPerspective(frame0, small_pan, (640, 360))
    rec = engine.update(flipped_pixels, pitch, frame_bgr=frame1)
    assert rec.valid and rec.status == "RECOVERED_FLOW" and rec.source == "ESTIMATED"

    # Without a continuous frame, teleport is rejected as TEMPORAL_TELEPORT_REJECTED / MISSING.
    engine2 = CalibrationEngine(CalibrationConfig(max_camera_center_jump_m=15.0))
    engine2.update(pixels, pitch)
    rej = engine2.update(flipped_pixels, pitch)
    assert not rej.valid and rej.status == "TEMPORAL_TELEPORT_REJECTED" and rej.source == "MISSING"


def test_consistent_smoothing_and_validation_fallback(camera):
    pitch, pixels, forward = camera
    engine = CalibrationEngine(CalibrationConfig(smoothing_alpha=0.7))
    engine.update(pixels, pitch)
    result = engine.update(pixels + [3, 1], pitch)
    # 70% of the new displacement in pitch space: the small observation is genuinely smoothed.
    blended_pitch = project(result.homography, pixels + [3, 1])
    old_pitch = project(np.linalg.inv(forward), pixels + [3, 1])
    np.testing.assert_allclose(blended_pitch, 0.3 * old_pitch + 0.7 * pitch, atol=0.5)
    assert 0.2 < result.reproj_err_px_median < 2.0
    strict = CalibrationEngine(CalibrationConfig(max_reproj_err_px=0.1))
    strict.update(pixels, pitch)
    fresh = strict.update(pixels + [3, 1], pitch)
    assert fresh.valid and fresh.reproj_err_px_median < 0.1
    np.testing.assert_allclose(project(np.linalg.inv(fresh.homography), pitch), pixels + [3, 1], atol=0.002)
    disabled = TemporalHomographyFilter(CalibrationConfig(smoothing_alpha=1))
    disabled.smooth(np.linalg.inv(forward))
    new = np.linalg.inv(np.array([[1., 0., 3], [0., 1., 1], [0., 0., 1]]) @ forward)
    np.testing.assert_allclose(disabled.smooth(new), new / new[2, 2])


def test_offscreen_corner_horizon_is_accepted_on_visible_inliers():
    """Zoomed broadcast camera whose vanishing line crosses off-screen far corner must PASS."""
    # Positive det(H_p2i) > 0, vanishing line at x = 8000 cm: visible left half (x <= 6000)
    # has w > 0 while off-screen far corner (x = 12000) has w = -0.5 < 0.
    H_p2i = np.array([[0.15, 0.0, 200.0], [0.0, 0.15, 100.0], [-1 / 8000.0, 0.0, 1.0]], dtype=np.float64)
    visible_pitch = np.array([
        [0, 1450], [0, 5550], [2015, 1450], [2015, 5550],
        [6000, 500], [6000, 3500], [6000, 6500],
    ], dtype=np.float64)
    visible_px = project(H_p2i, visible_pitch)
    H_i2p = np.linalg.inv(H_p2i)
    mask = np.ones(len(visible_pitch), dtype=bool)
    valid, reason, err = validate_homography(H_i2p, visible_px, visible_pitch, mask, CalibrationConfig())
    assert valid and reason == "OK" and err < 0.5


@pytest.mark.parametrize("kind", ["singular", "nonfinite", "mirror", "horizon", "error", "few_inliers"])
def test_validator_rejects_bad_geometry(camera, kind):
    pitch, pixels, forward = camera
    matrix = np.linalg.inv(forward)
    mask = np.ones(len(pitch), bool)
    if kind == "singular":
        matrix[2] = matrix[1]
    elif kind == "nonfinite":
        matrix[0, 0] = np.nan
    elif kind == "mirror":
        mirror = np.array([[-1, 0, 1800], [0, 1, 0], [0, 0, 1.]])
        pixels = project(mirror @ forward, pitch)
        matrix = np.linalg.inv(mirror @ forward)
    elif kind == "horizon":
        horizon = np.array([[0.1, 0, 100], [0, 0.1, 100], [-1 / 6000, 0, 1.]])
        # Keypoints on both sides of horizon, all with exact residuals.
        valid = pitch[:, 0] != 6000
        pitch = pitch[valid]
        pixels = project(horizon, pitch)
        matrix, mask = np.linalg.inv(horizon), np.ones(len(pitch), bool)
    elif kind == "error":
        pixels = pixels + 100
    else:
        mask[3:] = False
    valid, reason, _ = validate_homography(matrix, pixels, pitch, mask, CalibrationConfig())
    assert not valid and reason != "OK"


def test_projection_invalid_and_margin(camera):
    pitch, pixels, forward = camera
    engine = CalibrationEngine()
    result = engine.update(pixels, pitch)
    positions = project(forward, np.array([[-100, 200], [-500, 1000], [13000, 9000]]))
    points, sources = engine.project_points_m(np.vstack((positions, [np.nan, 10], [np.inf, 0])), result)
    assert sources == ["OBSERVED", "INVALID", "INVALID", "INVALID", "INVALID"]
    np.testing.assert_allclose(points[0], [-1, 2], atol=1e-4)
    assert points[1:] == [None] * 4
    assert engine.project_points_m([], result) == ([], [])


def test_no_stale_h_when_geometry_invalid_or_explicit_reset(camera):
    pitch, pixels, _ = camera
    engine = CalibrationEngine()
    engine.update(pixels, pitch, frame_bgr=textured_frame())
    line = np.array([[6000., y] for y in [100, 200, 300, 400, 500]])
    result = engine.update(line / 10, line, frame_bgr=textured_frame())
    assert not result.valid and result.status == "COLLINEAR_KEYPOINTS"
    assert engine.temporal.last_homography is None
    engine.update(pixels, pitch, frame_bgr=textured_frame())
    engine.reset()
    assert not engine.update([], [], frame_bgr=textured_frame()).valid


def test_ransac_failure_is_safe(camera, monkeypatch):
    pitch, pixels, _ = camera
    monkeypatch.setattr(cv2, "findHomography", lambda *args, **kwargs: (None, None))
    result = CalibrationEngine().update(pixels, pitch)
    assert not result.valid and result.status == "RANSAC_FAILED" and result.homography is None


@pytest.mark.parametrize("kwargs", [dict(min_inliers=3), dict(smoothing_alpha=0),
                                   dict(max_recovery_frames=-1), dict(min_spread_ratio=0),
                                   dict(ransac_reproj_threshold_px=float("nan"))])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        CalibrationConfig(**kwargs)


def test_bad_shapes_raise(camera):
    pitch, pixels, _ = camera
    with pytest.raises(ValueError):
        CalibrationEngine().update(pixels, pitch[:-1])
    with pytest.raises(ValueError):
        CalibrationEngine().update(pixels, pitch, np.ones((32, 1)))


def test_horizon_projection_is_invalid(camera):
    pitch, pixels, _ = camera
    engine = CalibrationEngine()
    result = engine.update(pixels, pitch)
    # Construct a pixel exactly on this camera's vanishing line.
    a, b, c = result.homography[2]
    assert abs(a) > 1e-12
    point = np.array([[-c / a, 0]])
    assert engine.project_points_m(point, result) == ([None], ["INVALID"])


def test_minimum_inliers_enforced(camera):
    pitch, pixels, _ = camera
    pixels = pixels.copy()
    pixels[:2] += [350, 250]
    config = CalibrationConfig(min_inliers=32)
    result = CalibrationEngine(config).update(pixels, pitch)
    assert not result.valid and result.status == "VALIDATION_FAILED"
    assert result.homography is None


def test_flow_forward_backward_inconsistency_is_rejected(camera, monkeypatch):
    pitch, pixels, _ = camera
    engine = CalibrationEngine()
    frame = textured_frame()
    engine.update(pixels, pitch, frame_bgr=frame)
    calls = 0

    def inconsistent(prev, curr, points, initial, **kwargs):
        nonlocal calls
        calls += 1
        return (points + 10, np.ones((len(points), 1), np.uint8),
                np.zeros((len(points), 1), np.float32))

    # Explicitly mocked failure injection, distinct from real LK tests above.
    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", inconsistent)
    result = engine.update([], [], frame_bgr=frame)
    assert calls == 2 and not result.valid and result.homography is None


def test_zero_recovery_cap(camera):
    pitch, pixels, _ = camera
    engine = CalibrationEngine(CalibrationConfig(max_recovery_frames=0))
    engine.update(pixels, pitch, frame_bgr=textured_frame())
    result = engine.update([], [], frame_bgr=textured_frame())
    assert not result.valid and result.status == "RECOVERY_EXHAUSTED"
