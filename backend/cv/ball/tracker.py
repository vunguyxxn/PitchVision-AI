"""NumPy constant-velocity association with gated observations and bounded coast."""
from dataclasses import dataclass, fields

import numpy as np

from .roi import BallROI, _frame_size, _integer, compute_ball_roi


@dataclass(frozen=True)
class BallTrackerConfig:
    max_gate_px: float = 120.0
    min_confidence: float = 0.25
    max_coast_frames: int = 5
    velocity_damping: float = 0.90
    ema_vel_alpha: float = 0.6
    roi_size: int = 640
    max_static_frames: int = 35
    static_radius_px: float = 4.0

    def __post_init__(self) -> None:
        for field in fields(self):
            if not np.isfinite(getattr(self, field.name)):
                raise ValueError(f"{field.name} must be finite")
        if self.max_gate_px <= 0:
            raise ValueError("max_gate_px must be positive")
        if self.static_radius_px < 0:
            raise ValueError("static_radius_px must be nonnegative")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must be in [0, 1]")
        if not 0 <= self.velocity_damping <= 1:
            raise ValueError("velocity_damping must be in [0, 1]")
        if not 0 < self.ema_vel_alpha <= 1:
            raise ValueError("ema_vel_alpha must be in (0, 1]")
        _integer(self.max_coast_frames, "max_coast_frames")
        _integer(self.roi_size, "roi_size", 1)
        _integer(self.max_static_frames, "max_static_frames", 1)


@dataclass(frozen=True)
class BallTrackState:
    detected: bool
    source: str
    pixel_position: tuple[float, float] | None
    bbox_xyxy: tuple[float, float, float, float] | None
    velocity_px_per_frame: tuple[float, float] | None
    confidence: float | None
    missed_frames: int
    use_roi: bool


class RobustBallTracker:
    """Single ball, full-frame pixels and frame-index time units.

    Updates strictly increase frame_id. Skipped frame IDs count as unobserved
    frames; velocity estimates divide by elapsed frame count. Reset for scene
    cuts/seeks/new clips. No identity or frame boundary is inferred here.
    """

    def __init__(self, config: BallTrackerConfig | None = None) -> None:
        self.config = config or BallTrackerConfig()
        self.reset()

    def reset(self) -> None:
        self._state = BallTrackState(False, "MISSING", None, None, None, None, 0, False)
        self._last_frame_id: int | None = None
        self._observed_frame_id: int | None = None
        self._observed_position: np.ndarray | None = None
        self._static_anchor: np.ndarray | None = None
        self._static_count: int = 0

    def suggest_roi(self, frame_wh: tuple[int, int]) -> BallROI | None:
        """Pure query for the next consecutive frame, not the last observed center."""
        _frame_size(frame_wh)
        state = self._state
        if not state.use_roi:
            return None
        prediction = np.asarray(state.pixel_position) + np.asarray(state.velocity_px_per_frame)
        if not np.isfinite(prediction).all():
            return None
        return compute_ball_roi(tuple(prediction), frame_wh, self.config.roi_size)

    @staticmethod
    def _candidates(bboxes_xyxy: np.ndarray, confidences: np.ndarray | None,
                    threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        boxes = np.asarray(bboxes_xyxy, dtype=np.float64)
        if boxes.ndim == 1 and boxes.size == 0:
            boxes = boxes.reshape(0, 4)
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("bboxes_xyxy must have shape (N, 4)")
        scores = np.ones(len(boxes)) if confidences is None else np.asarray(confidences, dtype=np.float64)
        if scores.shape != (len(boxes),):
            raise ValueError("confidences must have shape (N,)")
        valid = (np.isfinite(boxes).all(axis=1) & (boxes[:, 0] >= 0) & (boxes[:, 1] >= 0) &
                 (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]) &
                 np.isfinite(scores) & (scores >= threshold) & (scores <= 1))
        boxes, scores = boxes[valid], scores[valid]
        # Half-sums avoid overflow from adding large finite coordinates.
        centers = boxes[:, :2] * 0.5 + boxes[:, 2:] * 0.5
        return boxes, scores, centers

    def update(self, frame_id: int, bboxes_xyxy: np.ndarray,
               confidences: np.ndarray | None = None) -> BallTrackState:
        frame = _integer(frame_id, "frame_id")
        if self._last_frame_id is not None and frame <= self._last_frame_id:
            raise ValueError("frame_id must strictly increase; reset on seeks/new video")
        # Validate everything before mutating tracker state.
        boxes, scores, centers = self._candidates(bboxes_xyxy, confidences, self.config.min_confidence)
        delta = 1 if self._last_frame_id is None else frame - self._last_frame_id
        previous = self._state
        implicit_misses = previous.missed_frames + delta - 1
        active = previous.use_roi and implicit_misses <= self.config.max_coast_frames
        prediction, velocity = None, np.zeros(2)
        chosen: int | None = None
        if active:
            damping = self.config.velocity_damping
            # Each intervening unseen frame moves then damps the velocity.
            distance_factor = delta if damping == 1 else (1 - damping**delta) / (1 - damping)
            velocity = np.asarray(previous.velocity_px_per_frame, dtype=np.float64)
            prediction = np.asarray(previous.pixel_position) + velocity * distance_factor
            velocity = velocity * damping ** (delta - 1)
            distances = np.hypot(centers[:, 0] - prediction[0], centers[:, 1] - prediction[1])
            gate = self.config.max_gate_px * (1 + 0.5 * implicit_misses)
            eligible = np.flatnonzero(np.isfinite(distances) & (distances <= gate))
            if len(eligible):
                # Lowest distance first, highest confidence only for exact ties.
                order = np.lexsort((-scores[eligible], distances[eligible]))
                chosen = int(eligible[order[0]])
        elif len(boxes):
            chosen = int(np.argmax(scores))

        if chosen is not None:
            position = centers[chosen]
            # Static-FP unlock: a real ball in live play never stays pinned within static_radius_px
            # for max_static_frames consecutive OBSERVED frames (classic crowd/billboard FP lock).
            if (
                self._static_anchor is None
                or float(np.hypot(*(position - self._static_anchor))) > self.config.static_radius_px
            ):
                self._static_anchor = position.copy()
                self._static_count = 1
            else:
                self._static_count += 1

            if self._static_count >= self.config.max_static_frames:
                state = BallTrackState(False, "MISSING", None, None, None, None, 0, False)
                self._observed_position = None
                self._observed_frame_id = None
                self._static_anchor = None
                self._static_count = 0
            else:
                if active and self._observed_position is not None:
                    measured_velocity = (position - self._observed_position) / (frame - self._observed_frame_id)
                    alpha = self.config.ema_vel_alpha
                    velocity = alpha * measured_velocity + (1 - alpha) * velocity
                else:
                    velocity = np.zeros(2)
                confidence = float(scores[chosen]) if confidences is not None else None
                state = BallTrackState(True, "OBSERVED", tuple(position), tuple(boxes[chosen]),
                                       tuple(velocity), confidence, 0, True)
                self._observed_position = position.copy()
                self._observed_frame_id = frame
        else:
            missed = previous.missed_frames + delta
            if active and missed <= self.config.max_coast_frames and np.isfinite(prediction).all():
                confidence = (None if previous.confidence is None else
                              previous.confidence * 0.8**delta)
                state = BallTrackState(False, "ESTIMATED", tuple(prediction), None,
                                       tuple(velocity * self.config.velocity_damping),
                                       confidence, missed, True)
            else:
                state = BallTrackState(False, "MISSING", None, None, None, None, missed, False)
                self._observed_position = None
                self._observed_frame_id = None
                self._static_anchor = None
                self._static_count = 0
        self._state = state
        self._last_frame_id = frame
        return state
