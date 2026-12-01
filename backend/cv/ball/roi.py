"""Model-independent full-resolution ROI windows and coordinate translation."""
from dataclasses import dataclass
from math import floor
from numbers import Integral

import numpy as np


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _frame_size(frame_wh: tuple[int, int]) -> tuple[int, int]:
    if len(frame_wh) != 2:
        raise ValueError("frame_wh must contain width and height")
    return (_integer(frame_wh[0], "frame width", 1),
            _integer(frame_wh[1], "frame height", 1))


@dataclass(frozen=True)
class BallROI:
    """Half-open pixel bounds, with exclusive x2/y2 as in NumPy slicing."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            _integer(getattr(self, name), name)
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("ROI must have positive width and height")


def compute_ball_roi(predicted_xy: tuple[float, float], frame_wh: tuple[int, int],
                     roi_size: int = 640) -> BallROI:
    """Center then shift inside the frame, preserving size up to frame bounds.

    A finite prediction outside the frame gives a window at the nearest edge.
    Invalid dimensions/nonfinite centers raise ValueError, never a guessed ROI.
    """
    width, height = _frame_size(frame_wh)
    size = _integer(roi_size, "roi_size", 1)
    center = np.asarray(predicted_xy, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError("predicted_xy must be a finite (x, y) pair")
    crop_width, crop_height = min(size, width), min(size, height)
    x1 = min(max(floor(center[0] - crop_width / 2), 0), width - crop_width)
    y1 = min(max(floor(center[1] - crop_height / 2), 0), height - crop_height)
    return BallROI(x1, y1, x1 + crop_width, y1 + crop_height)


def roi_to_full_frame(bboxes_xyxy: np.ndarray, roi: BallROI) -> np.ndarray:
    """Translate unresized ROI-local boxes; output float64 never aliases input.

    Preserve invalid rows so the tracker can exclude them, rather than invent
    coordinates. Detector letterbox/resize inversion is the caller's job.
    """
    boxes = np.asarray(bboxes_xyxy, dtype=np.float64)
    if boxes.ndim == 1 and boxes.size == 0:
        boxes = boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("bboxes_xyxy must have shape (N, 4)")
    return boxes + np.array([roi.x1, roi.y1, roi.x1, roi.y1], dtype=np.float64)


def crop_roi(frame: np.ndarray, roi: BallROI) -> np.ndarray:
    """Independent image copy; reject out-of-frame manually constructed ROIs."""
    image = np.asarray(frame)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] == 0):
        raise ValueError("frame must have shape (H, W) or (H, W, C)")
    height, width = image.shape[:2]
    if roi.x2 > width or roi.y2 > height:
        raise ValueError("ROI exceeds frame bounds; compute it for this frame size")
    return image[roi.y1:roi.y2, roi.x1:roi.x2].copy()
