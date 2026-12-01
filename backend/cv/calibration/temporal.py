"""CPU temporal filtering and short-gap sparse optical-flow propagation."""
import cv2
import numpy as np

from .validator import (CalibrationConfig, normalize_homography, pitch_anchors,
                        project, validate_homography)


class TemporalHomographyFilter:
    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.config = config or CalibrationConfig()
        self.reset()

    def reset(self) -> None:
        self.last_homography: np.ndarray | None = None
        self.last_gray: np.ndarray | None = None
        self.last_scale: np.ndarray | None = None
        self.gap_count = 0
        self.last_confidence: float | None = None

    @staticmethod
    def prepare_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Downscale to <=640x360; scale matrix maps original to LK pixels."""
        frame = np.asarray(frame_bgr)
        if frame.dtype != np.uint8 or frame.ndim not in (2, 3):
            raise ValueError("frame must be a uint8 gray or BGR image")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        height, width = gray.shape
        factor = min(1.0, 640 / width, 360 / height)
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return gray, np.diag([size[0] / width, size[1] / height, 1.0])

    @staticmethod
    def in_frame_anchors_px(width: int, height: int) -> np.ndarray:
        """Five inner-frame visible pitch-band anchors avoiding stands and off-screen horizon."""
        return np.array(
            [
                [0.20 * width, 0.45 * height],
                [0.80 * width, 0.45 * height],
                [0.80 * width, 0.85 * height],
                [0.20 * width, 0.85 * height],
                [0.50 * width, 0.65 * height],
            ],
            dtype=np.float64,
        )

    def smooth(
        self,
        H_new: np.ndarray,
        anchors_px: np.ndarray | None = None,
    ) -> np.ndarray:
        """Blend projected visible anchors in pitch space, avoiding off-screen horizon blow-up.

        A jump clears the frame/flow history. The engine validates blended fits
        against current inliers before accepting them.
        """
        new = normalize_homography(H_new)
        previous = self.last_homography
        if previous is not None:
            if anchors_px is not None and len(anchors_px) >= 4:
                pts_px = np.asarray(anchors_px, dtype=np.float64)
                old_pitch = project(previous, pts_px)
                new_pitch = project(new, pts_px)
                displacement = np.linalg.norm(old_pitch - new_pitch, axis=1)
                if (
                    not np.isfinite(old_pitch).all()
                    or not np.isfinite(new_pitch).all()
                    or not np.isfinite(displacement).all()
                    or np.median(displacement) > self.config.max_temporal_jump_cm
                ):
                    self.reset()
                elif self.config.smoothing_alpha < 1:
                    blended_pitch = (
                        (1 - self.config.smoothing_alpha) * old_pitch
                        + self.config.smoothing_alpha * new_pitch
                    )
                    blended_h, _ = cv2.findHomography(pts_px, blended_pitch, method=0)
                    if blended_h is not None and np.isfinite(blended_h).all():
                        try:
                            new = normalize_homography(blended_h)
                        except (ValueError, np.linalg.LinAlgError):
                            pass
            else:
                anchors = pitch_anchors(self.config)
                new_image = project(np.linalg.inv(new), anchors)
                displacement = np.linalg.norm(project(previous, new_image) - anchors, axis=1)
                if not np.isfinite(displacement).all() or np.median(displacement) > self.config.max_temporal_jump_cm:
                    self.reset()
                elif self.config.smoothing_alpha < 1:
                    old_image = project(np.linalg.inv(previous), anchors)
                    if np.isfinite(old_image).all():
                        blended = ((1 - self.config.smoothing_alpha) * old_image +
                                   self.config.smoothing_alpha * new_image)
                        inverse, _ = cv2.findHomography(anchors, blended, method=0)
                        if inverse is not None:
                            try:
                                new = normalize_homography(np.linalg.inv(inverse))
                            except (ValueError, np.linalg.LinAlgError):
                                pass
        self.last_homography = new.copy()
        self.gap_count = 0
        return new

    def recover_with_optical_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray,
                                  H_prev: np.ndarray) -> np.ndarray | None:
        """H_prev and returned H use supplied gray-frame pixels (possibly resized).

        Forward/backward LK, photometric gating and RANSAC reject bad tracks.
        Returned mapping is H_prev @ inv(H_prev_to_curr); no stale fallback.
        The caller enforces the frame cap and decay.
        """
        if prev_gray.shape != curr_gray.shape:
            return None
        try:
            corners = cv2.goodFeaturesToTrack(prev_gray, maxCorners=300,
                                            qualityLevel=0.02, minDistance=7, blockSize=7)
            if corners is None or len(corners) < self.config.min_flow_inliers:
                return None
            lk = dict(winSize=(21, 21), maxLevel=3,
                      criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            tracked, forward, errors = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, corners, None, **lk)
            if tracked is None or forward is None or errors is None:
                return None
            back, backward, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, tracked, None, **lk)
            if back is None or backward is None:
                return None
            before, after = corners.reshape(-1, 2), tracked.reshape(-1, 2)
            good = ((forward.ravel() == 1) & (backward.ravel() == 1) &
                    (np.linalg.norm(back.reshape(-1, 2) - before, axis=1) < 1.5) &
                    (errors.ravel() < 20) & np.isfinite(after).all(axis=1))
            height, width = curr_gray.shape
            good &= (after[:, 0] >= 0) & (after[:, 0] < width) & (after[:, 1] >= 0) & (after[:, 1] < height)
            before, after = before[good], after[good]
            if len(before) < self.config.min_flow_inliers:
                return None
            # RANSAC tolerance scales with the engine's downscaled LK image.
            motion, mask = cv2.findHomography(before, after, cv2.RANSAC, 2.0)
            if motion is None or mask is None or mask.sum() < self.config.min_flow_inliers:
                return None
            if mask.sum() / len(before) < 0.6:
                return None
            # A static scoreboard can track through a cut: require the motion to
            # explain the image broadly, not only the surviving local corners.
            warped = cv2.warpPerspective(prev_gray, motion, (width, height))
            overlap = cv2.warpPerspective(np.ones_like(prev_gray), motion, (width, height)) > 0
            if overlap.mean() < 0.5:
                return None
            residual = np.abs(warped.astype(np.float32) - curr_gray.astype(np.float32))
            if np.median(residual[overlap]) > 30:
                return None
            estimate = normalize_homography(H_prev @ np.linalg.inv(motion))
            dst = project(H_prev, before)
            valid, _, _ = validate_homography(estimate, after, dst, mask, self.config)
            # A coherent but radical camera change is also a reset, not recovery.
            in_frame = self.in_frame_anchors_px(width, height)
            jump = np.linalg.norm(project(H_prev, in_frame) - project(estimate, in_frame), axis=1)
            if not valid or not np.isfinite(jump).all() or np.median(jump) > self.config.max_temporal_jump_cm:
                return None
            return estimate
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            return None
