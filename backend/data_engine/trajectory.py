"""Physical gates and causal EMA on explicit, contiguous track segments."""
from dataclasses import dataclass, fields
from math import isfinite

import numpy as np

from .loader import TrackSample, TrackSeries


@dataclass(frozen=True)
class TrajectoryConfig:
    max_player_speed_mps: float = 12.5
    smoothing_alpha: float = 0.5
    max_gap_s: float = 0.20

    def __post_init__(self) -> None:
        if not all(isfinite(getattr(self, f.name)) for f in fields(self)):
            raise ValueError("trajectory settings must be finite")
        if self.max_player_speed_mps <= 0 or self.max_gap_s <= 0:
            raise ValueError("speed ceiling and max_gap_s must be positive")
        if not 0 < self.smoothing_alpha <= 1:
            raise ValueError("smoothing_alpha must be in (0, 1]")


@dataclass(frozen=True)
class CleanedSample(TrackSample):
    clean_x_m: float | None
    clean_y_m: float | None
    speed_mps: float | None
    is_outlier: bool
    clean_source: str


def _continuous(dt: float, limit: float) -> bool:
    # Include a mathematically exact boundary despite timestamp subtraction.
    return 0 < dt <= limit + 1e-12


def clean_track_trajectory(series: TrackSeries, config: TrajectoryConfig | None = None) -> list[CleanedSample]:
    """Gate RAW displacement first; EMA never hides an impossible raw spike.

    Rejected/missing samples and long gaps reset history. The next usable
    sample starts a new segment, not a bridge over the rejected point.
    speed_mps describes the cleaned path; source records input evidence.
    Original TrackSample fields remain unchanged in each returned sample.
    """
    config = config or TrajectoryConfig()
    series.validate()
    result = []
    previous_raw = previous_clean = previous_time = None
    for sample in series.samples:
        base = {f.name: getattr(sample, f.name) for f in fields(TrackSample)}
        source = sample.position_source
        clean = None
        speed = None
        outlier = False
        if source in ("OBSERVED", "ESTIMATED"):
            raw = np.array([sample.pitch_x_m, sample.pitch_y_m], dtype=float)
            dt = None if previous_time is None else sample.timestamp_s - previous_time
            if dt is not None and _continuous(dt, config.max_gap_s):
                raw_speed = float(np.hypot(*(raw - previous_raw)) / dt)
                if not isfinite(raw_speed) or raw_speed > config.max_player_speed_mps + 1e-12:
                    outlier, source = True, "INVALID"
                else:
                    clean = config.smoothing_alpha * raw + (1 - config.smoothing_alpha) * previous_clean
                    speed = float(np.hypot(*(clean - previous_clean)) / dt)
            else:
                clean = raw.copy()
            if clean is not None:
                previous_raw, previous_clean, previous_time = raw, clean, sample.timestamp_s
        if clean is None:
            previous_raw = previous_clean = previous_time = None
        result.append(CleanedSample(**base, clean_x_m=None if clean is None else float(clean[0]),
                                    clean_y_m=None if clean is None else float(clean[1]),
                                    speed_mps=speed, is_outlier=outlier, clean_source=source))
    return result


def compute_track_kinematics(cleaned: list[CleanedSample], max_gap_s: float = 0.20) -> dict:
    """Sum only adjacent usable CLEANED samples; null metrics without an interval.

    observed_duration_s is summed accepted interval coverage (including
    ESTIMATED samples), not wall-clock span. Distances/speeds use EMA positions
    and can be attenuated by smoothing; alpha=1 disables that attenuation.
    """
    if not isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be finite and positive")
    valid = outliers = missing = invalid = estimated = 0
    distance = duration = 0.0
    speeds = []
    previous = last = None
    for sample in cleaned:
        if last is not None:
            if sample.track_id != last.track_id or sample.frame_id <= last.frame_id or sample.timestamp_s <= last.timestamp_s:
                raise ValueError("kinematics needs one strictly ordered track")
        last = sample
        outliers += int(sample.is_outlier)
        missing += int(sample.clean_source == "MISSING")
        invalid += int(sample.clean_source == "INVALID")
        usable = (sample.clean_source in ("OBSERVED", "ESTIMATED") and not sample.is_outlier and
                  sample.clean_x_m is not None and sample.clean_y_m is not None and
                  isfinite(sample.clean_x_m) and isfinite(sample.clean_y_m))
        if not usable:
            previous = None
            continue
        valid += 1
        estimated += int(sample.clean_source == "ESTIMATED")
        # A None speed marks the start of a new cleaning segment. Respect that
        # boundary even if this caller supplies a larger max_gap_s.
        if previous is not None and sample.speed_mps is not None:
            dt = sample.timestamp_s - previous.timestamp_s
            if _continuous(dt, max_gap_s):
                step = float(np.hypot(sample.clean_x_m - previous.clean_x_m,
                                      sample.clean_y_m - previous.clean_y_m))
                distance += step
                duration += dt
                speeds.append(step / dt)
        previous = sample
    return dict(valid_samples=valid, outlier_samples=outliers, missing_samples=missing,
                invalid_samples=invalid, estimated_samples=estimated,
                observed_duration_s=duration,
                total_distance_m=distance if speeds else None,
                mean_speed_mps=distance / duration if speeds else None,
                max_speed_mps=max(speeds) if speeds else None,
                pitch_assumption_note="Pipeline pitch coordinates in meters; reference dimensions are assumed, not measured stadium geometry.")
