"""Model-independent jersey crops; preserves the input image's color order."""
from math import ceil, floor
from numbers import Integral

import numpy as np


def crop_jersey_torso(
    frame: np.ndarray,
    bbox_xyxy: np.ndarray,
    y_range: tuple[float, float] = (0.15, 0.55),
    x_range: tuple[float, float] = (0.20, 0.80),
    min_size: int = 8,
) -> np.ndarray | None:
    """Crop ratios refer to the ORIGINAL bbox, then clamp to frame bounds.

    Floor starts and ceil ends cover fractional boundary pixels. Return an
    independent copy, or None for nonfinite/reversed/offscreen/tiny boxes.
    Malformed image/bbox shapes and invalid configuration raise ValueError.
    No resize, color conversion, model import or inference is performed.
    """
    if not isinstance(min_size, Integral) or isinstance(min_size, bool) or min_size < 1:
        raise ValueError("min_size must be a positive integer")
    for name, ratios in (("x_range", x_range), ("y_range", y_range)):
        pair = np.asarray(ratios, dtype=np.float64)
        if pair.shape != (2,) or not np.isfinite(pair).all() or not 0 <= pair[0] < pair[1] <= 1:
            raise ValueError(f"{name} must satisfy 0 <= start < end <= 1")
    frame = np.asarray(frame)
    if frame.ndim not in (2, 3) or (frame.ndim == 3 and frame.shape[2] == 0):
        raise ValueError("frame must have shape (H, W) or (H, W, C)")
    box = np.asarray(bbox_xyxy, dtype=np.float64)
    if box.shape != (4,):
        raise ValueError("bbox_xyxy must have shape (4,)")
    if not np.isfinite(box).all():
        return None
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    height, width = frame.shape[:2]
    # Convex interpolation also avoids overflow in x2-x1 for extreme boxes.
    left = max(0, min(width, floor((1 - x_range[0]) * x1 + x_range[0] * x2)))
    right = max(0, min(width, ceil((1 - x_range[1]) * x1 + x_range[1] * x2)))
    top = max(0, min(height, floor((1 - y_range[0]) * y1 + y_range[0] * y2)))
    bottom = max(0, min(height, ceil((1 - y_range[1]) * y1 + y_range[1] * y2)))
    if right - left < min_size or bottom - top < min_size:
        return None
    return frame[top:bottom, left:right].copy()
