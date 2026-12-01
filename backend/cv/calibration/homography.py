"""Robust pitch -> pixel estimation followed by safe inversion."""
from dataclasses import dataclass

import cv2
import numpy as np

from .validator import (CalibrationConfig, check_non_collinear, normalize_homography,
                        points_array, validate_homography)


@dataclass
class HomographyEstimate:
    valid: bool
    status: str
    homography: np.ndarray | None
    num_keypoints: int
    num_inliers: int
    reproj_err_px_median: float | None
    src_px: np.ndarray
    dst_cm: np.ndarray
    inlier_mask: np.ndarray


def estimate_homography_ransac(keypoints_xy: np.ndarray, pitch_vertices_cm: np.ndarray,
                               confidences: np.ndarray | None = None,
                               config: CalibrationConfig | None = None) -> HomographyEstimate:
    config = config or CalibrationConfig()
    src, dst = points_array(keypoints_xy), points_array(pitch_vertices_cm)
    if src.shape != dst.shape:
        raise ValueError("keypoints and pitch vertices must have matching (N, 2) shapes")
    keep = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1) & (src > 1).all(axis=1)
    if confidences is not None:
        confidence = np.asarray(confidences, dtype=np.float64)
        if confidence.shape != (len(src),):
            raise ValueError("confidences must have shape (N,)")
        keep &= np.isfinite(confidence) & (confidence >= config.min_keypoint_confidence) & (confidence <= 1)
    src, dst = src[keep], dst[keep]
    mask = np.zeros(len(src), dtype=bool)

    def result(status: str, matrix: np.ndarray | None = None,
               error: float | None = None) -> HomographyEstimate:
        return HomographyEstimate(matrix is not None, status, matrix, len(src),
                                  int(mask.sum()), error, src, dst, mask)

    if len(src) < config.min_keypoints:
        return result("INSUFFICIENT_KEYPOINTS")
    if not all(check_non_collinear(p, config.min_spread_ratio) for p in (src, dst)):
        return result("COLLINEAR_KEYPOINTS")
    try:
        # Crucial: RANSAC residuals are measured in destination units (pixels).
        inverse, inliers = cv2.findHomography(
            dst, src, method=cv2.RANSAC,
            ransacReprojThreshold=config.ransac_reproj_threshold_px)
        if inverse is None or inliers is None:
            return result("RANSAC_FAILED")
        mask = inliers.reshape(-1).astype(bool)
        matrix = normalize_homography(np.linalg.inv(inverse))
        valid, _, error = validate_homography(matrix, src, dst, mask, config)
        if int(mask.sum()) >= config.min_inliers:
            # Refit directly in pitch space on all RANSAC-vetted inliers to minimize
            # pitch-plane distortion while preserving pixel-unit outlier rejection.
            direct, _ = cv2.findHomography(src[mask], dst[mask], method=0)
            if direct is not None and np.isfinite(direct).all():
                try:
                    direct_norm = normalize_homography(direct)
                    direct_ok, _, direct_err = validate_homography(direct_norm, src, dst, mask, config)
                    if direct_ok:
                        matrix, valid, error = direct_norm, True, direct_err
                except (ValueError, np.linalg.LinAlgError):
                    pass
        return result("OK", matrix, error) if valid else result("VALIDATION_FAILED", error=error)
    except (cv2.error, ValueError, np.linalg.LinAlgError):
        return result("RANSAC_FAILED")
