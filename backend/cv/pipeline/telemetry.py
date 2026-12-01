"""Streaming metrics with the Phase 01 telemetry denominators, plus evidence counts."""
from collections import Counter

import numpy as np

from .schema import FrameRecord


class PipelineTelemetry:
    def __init__(self) -> None:
        self.statuses = Counter({s: 0 for s in (
            "OK", "RECOVERED_FLOW", "INSUFFICIENT_KEYPOINTS", "COLLINEAR_KEYPOINTS",
            "RANSAC_FAILED", "VALIDATION_FAILED", "RECOVERY_EXHAUSTED")})
        self.calibration = Counter()
        self.ball = Counter()
        self.reprojection: list[float] = []
        self.projections = self.outside = self.steps = self.jumps = 0
        self.transitions = self.flips = 0
        self.previous_pitch: dict[int, np.ndarray] = {}
        self.previous_team: dict[int, int] = {}

    def observe(self, record: FrameRecord) -> None:
        cal = record.calibration
        self.statuses[cal.status] += 1
        self.calibration[cal.source] += 1
        if cal.status == "OK" and cal.reproj_err_px_median is not None:
            self.reprojection.append(cal.reproj_err_px_median)
        current = {}
        for player in record.players:
            if player.class_id != 2:  # Phase 01 metrics use outfield players only.
                continue
            tid = player.track_id
            if tid is not None and player.team_id is not None:
                if tid in self.previous_team:
                    self.transitions += 1
                    self.flips += int(self.previous_team[tid] != player.team_id)
                self.previous_team[tid] = player.team_id
            if not cal.valid:
                continue
            self.projections += 1
            self.outside += int(player.position_source == "INVALID")
            if player.pitch_position is not None and tid is not None:
                point = np.asarray(player.pitch_position)
                current[tid] = point
                if tid in self.previous_pitch:
                    self.steps += 1
                    self.jumps += int(np.linalg.norm(point - self.previous_pitch[tid]) > 2)
        # Clear history across invalid calibration, missing tracks, or out-of-bounds.
        self.previous_pitch = current
        if record.ball is not None:
            source = record.ball.tracking_source or ("OBSERVED" if record.ball.detected else "MISSING")
            self.ball[source] += 1

    def summary(self) -> dict:
        return {
            "calibration_status_counts": dict(self.statuses),
            "calibration_observed_frames": self.calibration["OBSERVED"],
            "calibration_estimated_frames": self.calibration["ESTIMATED"],
            "calibration_missing_frames": self.calibration["MISSING"],
            "reproj_err_px_median": float(np.median(self.reprojection)) if self.reprojection else None,
            "out_of_pitch_rate_pct": 100 * self.outside / self.projections if self.projections else None,
            "step_jumps_gt_2m_pct": 100 * self.jumps / self.steps if self.steps else None,
            "team_flip_rate_pct": 100 * self.flips / self.transitions if self.transitions else None,
            "projection_samples": self.projections,
            "out_of_pitch_samples": self.outside,
            "step_samples": self.steps,
            "step_jumps_gt_2m": self.jumps,
            "team_transitions": self.transitions,
            "team_flips": self.flips,
            "ball_observed_frames": self.ball["OBSERVED"],
            "ball_estimated_frames": self.ball["ESTIMATED"],
            "ball_missing_frames": self.ball["MISSING"],
        }
