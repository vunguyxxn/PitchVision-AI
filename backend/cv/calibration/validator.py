"""CPU geometry checks; pitch coordinates are cm, image coordinates are pixels."""
from dataclasses import dataclass, fields

import numpy as np


FIFA_PITCH_PARAMS: dict[str, int] = {
    "length": 10500,
    "width": 6800,
    "penalty_box_length": 1650,
    "penalty_box_width": 4032,
    "goal_box_length": 550,
    "goal_box_width": 1832,
    "centre_circle_radius": 915,
    "penalty_spot_distance": 1100,
}


@dataclass(frozen=True)
class CalibrationConfig:
    """RANSAC thresholds apply to pitch -> image fits, hence are true pixels.

    Orientation assumes pitch x/y and image x/y have the same handedness.
    min_spread_ratio is the smaller/larger centered singular-value ratio.
    smoothing_alpha weights the new observation (1 disables smoothing).
    """

    min_keypoints: int = 4
    min_keypoint_confidence: float = 0.5
    ransac_reproj_threshold_px: float = 60.0
    min_inliers: int = 4
    max_reproj_err_px: float = 35.0
    pitch_length_cm: float = 10500.0
    pitch_width_cm: float = 6800.0
    pitch_margin_cm: float = 200.0
    min_spread_ratio: float = 0.02
    max_temporal_jump_cm: float = 500.0
    max_camera_center_jump_m: float = 15.0
    smoothing_alpha: float = 0.30
    max_recovery_frames: int = 5
    min_flow_inliers: int = 12

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if not np.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        for name in ("min_keypoints", "min_inliers", "min_flow_inliers"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 4:
                raise ValueError(f"{name} must be an integer >= 4")
        if not isinstance(self.max_recovery_frames, int) or self.max_recovery_frames < 0:
            raise ValueError("max_recovery_frames must be a nonnegative integer")
        for name in ("ransac_reproj_threshold_px", "max_reproj_err_px",
                     "pitch_length_cm", "pitch_width_cm", "max_temporal_jump_cm",
                     "max_camera_center_jump_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.pitch_margin_cm < 0:
            raise ValueError("pitch_margin_cm must be nonnegative")
        if not 0 <= self.min_keypoint_confidence <= 1:
            raise ValueError("min_keypoint_confidence must be in [0, 1]")
        if not 0 < self.min_spread_ratio <= 1 or not 0 < self.smoothing_alpha <= 1:
            raise ValueError("spread ratio and smoothing alpha must be in (0, 1]")


def points_array(points: np.ndarray) -> np.ndarray:
    result = np.asarray(points, dtype=np.float64)
    if result.size == 0 and result.ndim == 1:
        result = result.reshape(0, 2)
    if result.ndim != 2 or result.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    return result


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Explicit homogeneous division: horizon points stay NaN, never (0, 0)."""
    points = points_array(points)
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    result = np.full((len(points), 2), np.nan)
    usable = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 2]) > 1e-10)
    result[usable] = homogeneous[usable, :2] / homogeneous[usable, 2, None]
    return result


def normalize_homography(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    scale = np.max(np.abs(matrix))
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or scale == 0:
        raise ValueError("invalid homography")
    return matrix / (matrix[2, 2] if abs(matrix[2, 2]) > scale * 1e-12 else scale)


def pitch_anchors(config: CalibrationConfig) -> np.ndarray:
    length, width = config.pitch_length_cm, config.pitch_width_cm
    return np.array([[0, 0], [length, 0], [length, width], [0, width],
                     [length / 2, width / 2]], dtype=np.float64)


def check_non_collinear(points_2d: np.ndarray, min_spread_ratio: float = 0.02) -> bool:
    points = points_array(points_2d)
    if len(points) < 4 or not np.isfinite(points).all():
        return False
    singular = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(singular[0] > 1e-8 and singular[1] / singular[0] >= min_spread_ratio)


def compute_reprojection_error_px(H_img_to_pitch: np.ndarray, src_px: np.ndarray,
                                  dst_cm: np.ndarray) -> np.ndarray:
    """Return per-correspondence Euclidean error in IMAGE pixels, not cm."""
    src_px, dst_cm = points_array(src_px), points_array(dst_cm)
    if src_px.shape != dst_cm.shape:
        raise ValueError("correspondence shapes must match")
    try:
        projected = project(np.linalg.inv(H_img_to_pitch), dst_cm)
        errors = np.linalg.norm(projected - src_px, axis=1)
        return np.where(np.isfinite(errors), errors, np.inf)
    except np.linalg.LinAlgError:
        return np.full(len(src_px), np.inf)


def validate_homography(H_img_to_pitch: np.ndarray, src_px: np.ndarray,
                        dst_cm: np.ndarray, inlier_mask: np.ndarray,
                        config: CalibrationConfig) -> tuple[bool, str, float | None]:
    """Reject singular, mirrored, collapsed, horizon-crossing or inaccurate fits.

    det(H)/w**3 is the local Jacobian determinant, invariant to H's scale.
    A raw determinant sign alone is not invariant and is not sufficient.
    """
    src, dst = points_array(src_px), points_array(dst_cm)
    mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
    if src.shape != dst.shape or len(mask) != len(src):
        raise ValueError("correspondences and inlier mask must match")
    if mask.sum() < config.min_inliers:
        return False, "too few inliers", None
    src, dst = src[mask], dst[mask]
    if not all(check_non_collinear(p, config.min_spread_ratio) for p in (src, dst)):
        return False, "degenerate inlier spread", None
    try:
        matrix = normalize_homography(H_img_to_pitch)
        if np.linalg.matrix_rank(matrix) != 3:
            return False, "rank deficient", None
        inverse = normalize_homography(np.linalg.inv(matrix))
        # Linear denominators on the observed visible inlier domain certify no internal horizon
        # without falsely rejecting zoomed broadcast cameras on off-screen stadium corners.
        for transform, domain in ((matrix, src), (inverse, dst)):
            denominators = np.column_stack((domain, np.ones(len(domain)))) @ transform[2]
            if (np.abs(denominators).min() <= 1e-9 or
                    not (np.all(denominators > 0) or np.all(denominators < 0))):
                return False, "projective horizon", None
            jacobians = np.linalg.det(transform) / denominators**3
            if not np.isfinite(jacobians).all() or np.any(jacobians <= 1e-10):
                return False, "mirrored or collapsed orientation", None
        error = float(np.median(compute_reprojection_error_px(matrix, src, dst)))
        if not np.isfinite(error) or error > config.max_reproj_err_px:
            return False, "reprojection error", error
        return True, "OK", error
    except (ValueError, np.linalg.LinAlgError):
        return False, "nonfinite or singular homography", None
