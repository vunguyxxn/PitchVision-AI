"""Lightweight CPU hard scene-cut detector for broadcast football video."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SceneCutResult:
    is_cut: bool
    hist_diff: float
    gray_mad: float


class SceneCutDetector:
    """Detect abrupt camera cuts / replay transitions without triggering on smooth pans.

    Computes HSV hue-saturation histogram Bhattacharyya distance and grayscale Mean
    Absolute Difference (MAD) on downscaled consecutive frames.
    """

    def __init__(
        self,
        downscale_wh: tuple[int, int] = (320, 180),
        hist_diff_threshold: float = 0.35,
        gray_mad_threshold: float = 30.0,
        require_both: bool = True,
    ) -> None:
        self.downscale_wh = (int(downscale_wh[0]), int(downscale_wh[1]))
        self.hist_diff_threshold = float(hist_diff_threshold)
        self.gray_mad_threshold = float(gray_mad_threshold)
        self.require_both = bool(require_both)
        self._prev_hist: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_hist = None
        self._prev_gray = None

    def update(self, frame_bgr: np.ndarray) -> SceneCutResult:
        if frame_bgr.ndim == 2:
            bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        else:
            bgr = frame_bgr

        small = cv2.resize(bgr, self.downscale_wh, interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if self._prev_hist is None or self._prev_gray is None:
            self._prev_hist = hist
            self._prev_gray = gray
            return SceneCutResult(is_cut=False, hist_diff=0.0, gray_mad=0.0)

        hist_diff = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
        gray_mad = float(np.abs(gray - self._prev_gray).mean())

        self._prev_hist = hist
        self._prev_gray = gray

        over_hist = hist_diff >= self.hist_diff_threshold
        over_gray = gray_mad >= self.gray_mad_threshold
        is_cut = (over_hist and over_gray) if self.require_both else (over_hist or over_gray)
        return SceneCutResult(is_cut=is_cut, hist_diff=hist_diff, gray_mad=gray_mad)
