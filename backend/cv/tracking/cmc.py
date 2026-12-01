"""CPU sparse optical-flow Camera Motion Compensation (CMC) for broadcast video."""
from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY_AFFINE = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


@dataclass(frozen=True)
class CMCResult:
    valid: bool
    affine_2x3: np.ndarray
    num_inliers: int
    num_tracked: int


def warp_boxes_xyxy(boxes_xyxy: np.ndarray, affine_2x3: np.ndarray) -> np.ndarray:
    """Warp Nx4 [x1, y1, x2, y2] boxes through a 2x3 affine matrix (prev -> curr)."""
    boxes = np.asarray(boxes_xyxy, dtype=np.float64)
    if boxes.size == 0:
        return boxes.reshape(0, 4).astype(np.float32)
    single = boxes.ndim == 1
    if single:
        boxes = boxes.reshape(1, 4)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    corners = np.stack(
        [
            np.stack([x1, y1], axis=1),
            np.stack([x2, y1], axis=1),
            np.stack([x2, y2], axis=1),
            np.stack([x1, y2], axis=1),
        ],
        axis=1,
    )  # (N, 4, 2)
    a = np.asarray(affine_2x3, dtype=np.float64)
    warped = corners @ a[:, :2].T + a[:, 2]  # (N, 4, 2)
    out = np.stack(
        [
            warped[:, :, 0].min(axis=1),
            warped[:, :, 1].min(axis=1),
            warped[:, :, 0].max(axis=1),
            warped[:, :, 1].max(axis=1),
        ],
        axis=1,
    ).astype(np.float32)
    return out[0] if single else out


def _mask_boxes(shape_hw: tuple[int, int], boxes_xyxy: np.ndarray | None, sx: float, sy: float, pad: int = 4) -> np.ndarray:
    h, w = shape_hw
    mask = np.full((h, w), 255, dtype=np.uint8)
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return mask
    boxes = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    for x1, y1, x2, y2 in boxes:
        ix1 = max(0, int(np.floor(x1 / sx)) - pad)
        iy1 = max(0, int(np.floor(y1 / sy)) - pad)
        ix2 = min(w, int(np.ceil(x2 / sx)) + pad)
        iy2 = min(h, int(np.ceil(y2 / sy)) + pad)
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = 0
    return mask


class SparseOpticalFlowCMC:
    """Estimate inter-frame 2x3 affine camera motion on CPU via Shi-Tomasi + FB-LK + RANSAC."""

    def __init__(
        self,
        max_width: int = 640,
        max_corners: int = 300,
        quality_level: float = 0.01,
        min_distance: int = 12,
        fb_max_error: float = 1.5,
        ransac_reproj_threshold: float = 3.0,
        min_inliers: int = 8,
    ) -> None:
        self.max_width = int(max_width)
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.fb_max_error = float(fb_max_error)
        self.ransac_reproj_threshold = float(ransac_reproj_threshold)
        self.min_inliers = int(min_inliers)
        self._prev_gray: np.ndarray | None = None
        self._prev_boxes: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_boxes = None

    def _to_downscaled_gray(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
        gray = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if w > self.max_width:
            new_w = self.max_width
            new_h = max(1, int(round(h * (new_w / w))))
            small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
            return small, w / float(new_w), h / float(new_h)
        return gray, 1.0, 1.0

    def estimate(
        self,
        frame_bgr: np.ndarray,
        mask_boxes_xyxy: np.ndarray | None = None,
    ) -> CMCResult:
        curr_gray, sx, sy = self._to_downscaled_gray(frame_bgr)
        curr_boxes = None if mask_boxes_xyxy is None else np.asarray(mask_boxes_xyxy, dtype=np.float32).copy()

        if self._prev_gray is None or self._prev_gray.shape != curr_gray.shape:
            self._prev_gray = curr_gray
            self._prev_boxes = curr_boxes
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=0)

        prev_mask = _mask_boxes(self._prev_gray.shape, self._prev_boxes, sx, sy)
        prev_pts = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=prev_mask,
        )

        if prev_pts is None or len(prev_pts) < self.min_inliers:
            self._prev_gray = curr_gray
            self._prev_boxes = curr_boxes
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=0)

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        next_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, curr_gray, prev_pts, None, **lk_params)
        if next_pts is None or st_fwd is None:
            self._prev_gray = curr_gray
            self._prev_boxes = curr_boxes
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=0)

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, self._prev_gray, next_pts, None, **lk_params)
        if back_pts is None or st_bwd is None:
            self._prev_gray = curr_gray
            self._prev_boxes = curr_boxes
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=0)

        p0 = prev_pts.reshape(-1, 2)
        p1 = next_pts.reshape(-1, 2)
        pb = back_pts.reshape(-1, 2)
        fb_err = np.linalg.norm(p0 - pb, axis=1)
        valid_mask = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err <= self.fb_max_error)

        # Also exclude tracked points landing inside current-frame masked boxes
        if curr_boxes is not None and len(curr_boxes) > 0 and valid_mask.any():
            curr_mask = _mask_boxes(curr_gray.shape, curr_boxes, sx, sy)
            h_s, w_s = curr_gray.shape
            xi = np.clip(np.round(p1[:, 0]).astype(int), 0, w_s - 1)
            yi = np.clip(np.round(p1[:, 1]).astype(int), 0, h_s - 1)
            valid_mask &= curr_mask[yi, xi] > 0

        src = p0[valid_mask]
        dst = p1[valid_mask]
        num_tracked = int(len(src))

        self._prev_gray = curr_gray
        self._prev_boxes = curr_boxes

        if num_tracked < self.min_inliers:
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=num_tracked)

        m_small, inliers = cv2.estimateAffinePartial2D(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_threshold,
            maxIters=1000,
            confidence=0.99,
        )
        if m_small is None or inliers is None or not np.isfinite(m_small).all():
            return CMCResult(valid=False, affine_2x3=IDENTITY_AFFINE.copy(), num_inliers=0, num_tracked=num_tracked)

        num_inliers = int(inliers.sum())
        scale = float(np.hypot(m_small[0, 0], m_small[1, 0]))
        if num_inliers < self.min_inliers or not (0.7 <= scale <= 1.4):
            return CMCResult(
                valid=False,
                affine_2x3=IDENTITY_AFFINE.copy(),
                num_inliers=num_inliers,
                num_tracked=num_tracked,
            )

        m_full = np.array(
            [
                [m_small[0, 0], m_small[0, 1] * (sx / sy), m_small[0, 2] * sx],
                [m_small[1, 0] * (sy / sx), m_small[1, 1], m_small[1, 2] * sy],
            ],
            dtype=np.float64,
        )
        return CMCResult(valid=True, affine_2x3=m_full, num_inliers=num_inliers, num_tracked=num_tracked)
