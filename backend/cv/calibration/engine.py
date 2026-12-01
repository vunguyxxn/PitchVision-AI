"""Standalone calibration API. No model imports, inference or GPU operations."""
from dataclasses import dataclass

import numpy as np

from .homography import estimate_homography_ransac
from .temporal import TemporalHomographyFilter
from .validator import (CalibrationConfig, normalize_homography, points_array,
                        project, validate_homography)


@dataclass
class CalibrationResult:
    valid: bool
    status: str
    source: str
    homography: np.ndarray | None
    num_keypoints: int
    num_inliers: int
    reproj_err_px_median: float | None
    confidence: float | None
    pitch_assumption_note: str


class CalibrationEngine:
    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self.temporal = TemporalHomographyFilter(self.config)

    def reset(self) -> None:
        self.temporal.reset()

    def update(self, keypoints_xy: np.ndarray, pitch_vertices_cm: np.ndarray,
               confidences: np.ndarray | None = None,
               frame_bgr: np.ndarray | None = None) -> CalibrationResult:
        estimate = estimate_homography_ransac(keypoints_xy, pitch_vertices_cm, confidences, self.config)
        note = (f"Assumed reference pitch {self.config.pitch_length_cm / 100:g} x "
                f"{self.config.pitch_width_cm / 100:g} m; not measured stadium dimensions.")
        gray, scale = (self.temporal.prepare_frame(frame_bgr) if frame_bgr is not None else (None, None))
        state = self.temporal
        if estimate.valid:
            # Camera-teleport / left<->right symmetry guard on continuous shots:
            # reject physically impossible single-frame camera-center teleports (> max_camera_center_jump_m).
            teleport_rejected = False
            if state.last_homography is not None:
                if frame_bgr is not None:
                    h_img, w_img = frame_bgr.shape[:2]
                    center_px = np.array([[w_img * 0.5, h_img * 0.5]], dtype=np.float64)
                else:
                    center_px = np.mean(estimate.src_px[estimate.inlier_mask], axis=0, keepdims=True)
                prev_c = project(state.last_homography, center_px)[0]
                new_c = project(estimate.homography, center_px)[0]
                if (
                    np.isfinite(prev_c).all()
                    and np.isfinite(new_c).all()
                    and float(np.linalg.norm(new_c - prev_c)) / 100.0 > self.config.max_camera_center_jump_m
                ):
                    teleport_rejected = True

            if not teleport_rejected:
                # Smooth directly on the observed visible pitch landmarks (always on the pitch plane).
                anchors_px = estimate.src_px[estimate.inlier_mask]
                matrix = state.smooth(estimate.homography, anchors_px=anchors_px)
                valid, _, error = validate_homography(matrix, estimate.src_px, estimate.dst_cm,
                                                      estimate.inlier_mask, self.config)
                if not valid:
                    matrix, error = estimate.homography, estimate.reproj_err_px_median
                confidence = float(np.clip(estimate.num_inliers / estimate.num_keypoints *
                                          np.exp(-error / self.config.max_reproj_err_px), 0, 1))
                state.last_homography = matrix.copy()
                state.last_gray, state.last_scale = gray, scale
                state.last_confidence = confidence
                return CalibrationResult(True, "OK", "OBSERVED", matrix.copy(), estimate.num_keypoints,
                                         estimate.num_inliers, error, confidence, note)

            status = "TEMPORAL_TELEPORT_REJECTED"
        else:
            status = estimate.status

        # Keypoint dropouts or symmetry teleports permit bounded LK optical-flow recovery.
        if status in ("INSUFFICIENT_KEYPOINTS", "TEMPORAL_TELEPORT_REJECTED") and state.last_homography is not None:
            if state.gap_count >= self.config.max_recovery_frames:
                status = "RECOVERY_EXHAUSTED"
            elif (gray is not None and state.last_gray is not None and
                  state.last_scale is not None and np.array_equal(scale, state.last_scale)):
                previous_gray_h = state.last_homography @ np.linalg.inv(scale)
                recovered = state.recover_with_optical_flow(state.last_gray, gray, previous_gray_h)
                if recovered is not None:
                    matrix = normalize_homography(recovered @ scale)
                    state.gap_count += 1
                    confidence = float(state.last_confidence * 0.8)
                    state.last_homography = matrix.copy()
                    state.last_gray, state.last_scale = gray, scale
                    state.last_confidence = confidence
                    # Flow inliers/errors are not observed pitch-keypoint metrics.
                    return CalibrationResult(True, "RECOVERED_FLOW", "ESTIMATED", matrix.copy(),
                                             estimate.num_keypoints, 0, None, confidence, note)
        self.reset()
        return CalibrationResult(False, status, "MISSING", None, estimate.num_keypoints,
                                 estimate.num_inliers, estimate.reproj_err_px_median, None, note)

    def project_points_m(self, points_px: np.ndarray, result: CalibrationResult
                         ) -> tuple[list[list[float] | None], list[str]]:
        points = points_array(points_px)
        if not result.valid or result.homography is None:
            return [None] * len(points), ["MISSING"] * len(points)
        positions = project(result.homography, points)
        margin = self.config.pitch_margin_cm
        usable = (np.isfinite(positions).all(axis=1) &
                  (positions[:, 0] >= -margin) &
                  (positions[:, 0] <= self.config.pitch_length_cm + margin) &
                  (positions[:, 1] >= -margin) &
                  (positions[:, 1] <= self.config.pitch_width_cm + margin))
        coordinates = [p.tolist() if good else None for p, good in zip(positions / 100, usable)]
        sources = [result.source if good else "INVALID" for good in usable]
        return coordinates, sources
