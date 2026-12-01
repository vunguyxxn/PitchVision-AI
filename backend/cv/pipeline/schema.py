"""Structured per-frame CV output schema with explicit data-integrity invariants.

Pitch coordinates are expressed in meters using upstream SoccerPitchConfiguration
default dimensions (120.0 x 70.0 m) unless a venue-calibrated model is supplied.
Out-of-pitch (outside +-2.0 m margin) or non-finite projections are recorded as
position_source="INVALID" with pitch_position=None so downstream analytics never
consume unvalidated coordinates.
"""
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_PITCH_LENGTH_M = 120.0
DEFAULT_PITCH_WIDTH_M = 70.0
FIFA_PITCH_LENGTH_M = 105.0
FIFA_PITCH_WIDTH_M = 68.0
PITCH_MARGIN_M = 2.0
PITCH_ASSUMPTION_NOTE = (
    "Upstream SoccerPitchConfiguration default 120.0 x 70.0 m "
    "(assumed reference dimensions, not measured stadium size)."
)
FIFA_PITCH_ASSUMPTION_NOTE = (
    "Assumed FIFA standard reference pitch 105.0 x 68.0 m "
    "(penalty box 16.5 x 40.32 m; not measured stadium size)."
)


class PositionSource(str, Enum):
    OBSERVED = "OBSERVED"
    ESTIMATED = "ESTIMATED"
    INVALID = "INVALID"
    MISSING = "MISSING"


class CalibrationStatus(str, Enum):
    OK = "OK"
    RECOVERED_FLOW = "RECOVERED_FLOW"
    COLLINEAR_KEYPOINTS = "COLLINEAR_KEYPOINTS"
    RANSAC_FAILED = "RANSAC_FAILED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    TEMPORAL_TELEPORT_REJECTED = "TEMPORAL_TELEPORT_REJECTED"
    RECOVERY_EXHAUSTED = "RECOVERY_EXHAUSTED"
    INSUFFICIENT_KEYPOINTS = "INSUFFICIENT_KEYPOINTS"
    SOLVER_FAILED = "SOLVER_FAILED"
    NON_FINITE = "NON_FINITE"


_VALID_SOURCES = {s.value for s in PositionSource}
_VALID_CAL_STATUSES = {s.value for s in CalibrationStatus}


@dataclass
class CalibrationRecord:
    valid: bool
    status: str
    num_keypoints: int
    reproj_err_px_median: float | None = None
    homography: list[list[float]] | None = None
    source: str = PositionSource.OBSERVED.value
    num_inliers: int | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.status not in _VALID_CAL_STATUSES:
            raise ValueError(f"Unsupported calibration status: {self.status}")
        if self.valid and self.status not in ("OK", "RECOVERED_FLOW"):
            raise ValueError("valid=True requires status='OK' or 'RECOVERED_FLOW'")
        if not self.valid and self.homography is not None:
            raise ValueError("valid=False requires homography=None")
        expected = "ESTIMATED" if self.status == "RECOVERED_FLOW" else "OBSERVED"
        if not self.valid:
            expected = "MISSING"
        if self.source == "OBSERVED":
            self.source = expected
        if self.source != expected:
            raise ValueError(f"calibration source must be {expected}")
        if self.num_inliers is not None and self.num_inliers < 0:
            raise ValueError("num_inliers must be nonnegative")
        if self.confidence is not None and (not isfinite(self.confidence) or not 0 <= self.confidence <= 1):
            raise ValueError("confidence must be finite in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "status": str(self.status),
            "num_keypoints": int(self.num_keypoints),
            "source": self.source,
            "num_inliers": self.num_inliers,
            "confidence": self.confidence,
            "reproj_err_px_median": (
                None if self.reproj_err_px_median is None else float(self.reproj_err_px_median)
            ),
            "homography": (
                None
                if self.homography is None
                else [[float(v) for v in row] for row in self.homography]
            ),
        }


@dataclass
class PlayerRecord:
    track_id: int | None
    class_id: int
    role: str
    team_id: int | None
    bbox_xyxy: list[float]
    pixel_position: list[float]
    pitch_position: list[float] | None
    detection_confidence: float | None
    calibration_valid: bool
    position_source: str
    position_confidence: float | None = None

    def __post_init__(self) -> None:
        if self.position_source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported position_source: {self.position_source}")
        if not self.calibration_valid:
            if self.pitch_position is not None:
                raise ValueError("calibration_valid=False requires pitch_position=None")
            if self.position_source != PositionSource.MISSING.value:
                raise ValueError("calibration_valid=False requires position_source='MISSING'")
        if self.position_source in (PositionSource.MISSING.value, PositionSource.INVALID.value):
            if self.pitch_position is not None:
                raise ValueError(f"position_source={self.position_source} requires pitch_position=None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": None if self.track_id is None else int(self.track_id),
            "class_id": int(self.class_id),
            "role": str(self.role),
            "team_id": None if self.team_id is None else int(self.team_id),
            "bbox_xyxy": [float(v) for v in self.bbox_xyxy],
            "pixel_position": [float(v) for v in self.pixel_position],
            "pitch_position": (
                None if self.pitch_position is None else [float(v) for v in self.pitch_position]
            ),
            "detection_confidence": (
                None if self.detection_confidence is None else float(self.detection_confidence)
            ),
            "calibration_valid": bool(self.calibration_valid),
            "position_source": str(self.position_source),
            "position_confidence": (
                None if self.position_confidence is None else float(self.position_confidence)
            ),
        }


@dataclass
class BallRecord:
    detected: bool
    bbox_xyxy: list[float] | None = None
    pixel_position: list[float] | None = None
    pitch_position: list[float] | None = None
    detection_confidence: float | None = None
    position_source: str = PositionSource.MISSING.value
    # Tracking evidence is independent of pitch calibration validity.
    tracking_source: str | None = None
    missed_frames: int | None = None

    def __post_init__(self) -> None:
        if self.position_source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported position_source: {self.position_source}")
        if not self.detected:
            if self.bbox_xyxy is not None:
                raise ValueError("detected=False requires bbox_xyxy=None")
            if self.position_source == PositionSource.OBSERVED.value:
                raise ValueError("detected=False cannot have position_source='OBSERVED'")
            if self.position_source == PositionSource.ESTIMATED.value and self.pixel_position is None:
                raise ValueError("ESTIMATED requires pixel_position")
        if self.tracking_source is not None:
            if self.tracking_source not in ("OBSERVED", "ESTIMATED", "MISSING"):
                raise ValueError("unsupported ball tracking_source")
            if self.detected != (self.tracking_source == "OBSERVED"):
                raise ValueError("detected must match tracking_source")
        if self.position_source in (PositionSource.MISSING.value, PositionSource.INVALID.value):
            if self.pitch_position is not None:
                raise ValueError(f"position_source={self.position_source} requires pitch_position=None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "detected": bool(self.detected),
            "tracking_source": self.tracking_source,
            "missed_frames": self.missed_frames,
            "bbox_xyxy": None if self.bbox_xyxy is None else [float(v) for v in self.bbox_xyxy],
            "pixel_position": (
                None if self.pixel_position is None else [float(v) for v in self.pixel_position]
            ),
            "pitch_position": (
                None if self.pitch_position is None else [float(v) for v in self.pitch_position]
            ),
            "detection_confidence": (
                None if self.detection_confidence is None else float(self.detection_confidence)
            ),
            "position_source": str(self.position_source),
        }


@dataclass
class FrameRecord:
    frame_id: int
    timestamp_s: float
    calibration: CalibrationRecord
    players: list[PlayerRecord] = field(default_factory=list)
    ball: BallRecord | None = None
    keypoints_xy: list[list[float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.frame_id < 0:
            raise ValueError("frame_id must be non-negative")
        if not self.calibration.valid:
            for player in self.players:
                if player.calibration_valid or player.pitch_position is not None:
                    raise ValueError("Invalid calibration cannot carry player pitch_position")
                if player.position_source != PositionSource.MISSING.value:
                    raise ValueError("Invalid calibration requires player position_source='MISSING'")
            if self.ball is not None:
                if self.ball.pitch_position is not None:
                    raise ValueError("Invalid calibration cannot carry ball pitch_position")
                if self.ball.position_source != PositionSource.MISSING.value:
                    raise ValueError("Invalid calibration requires ball position_source='MISSING'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": int(self.frame_id),
            "timestamp_s": float(self.timestamp_s),
            "calibration": self.calibration.to_dict(),
            "players": [p.to_dict() for p in self.players],
            "ball": None if self.ball is None else self.ball.to_dict(),
            "keypoints_xy": [[float(v) for v in pt] for pt in self.keypoints_xy],
        }
