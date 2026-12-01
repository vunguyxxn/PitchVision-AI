"""Player-window summaries over cleaned coordinates; no identity inference."""
from math import isfinite
from numbers import Integral

import numpy as np

from backend.data_engine import CleanedSample, compute_track_kinematics


def _usable(sample: CleanedSample) -> bool:
    return (sample.clean_source in ("OBSERVED", "ESTIMATED") and not sample.is_outlier and
            sample.clean_x_m is not None and sample.clean_y_m is not None and
            isfinite(sample.clean_x_m) and isfinite(sample.clean_y_m))


def compute_player_heatmap(
    cleaned: list[CleanedSample], grid_xy: tuple[int, int] = (12, 8),
    pitch_length_m: float = 120.0, pitch_width_m: float = 70.0,
) -> list[list[float]] | None:
    """Sample occupancy (not time weighting), rows=y and columns=x.

    Clamp finite usable coordinates to pitch edges for binning only. No points
    or frames are inserted; estimated positions retain their input evidence.
    """
    if len(grid_xy) != 2 or any(not isinstance(n, Integral) or isinstance(n, (bool, np.bool_)) or n < 1
                                for n in grid_xy):
        raise ValueError("grid_xy must contain two positive integers")
    if any(not isfinite(v) or v <= 0 for v in (pitch_length_m, pitch_width_m)):
        raise ValueError("pitch dimensions must be finite and positive")
    points = np.asarray([[s.clean_x_m, s.clean_y_m] for s in cleaned if _usable(s)], dtype=float)
    if not len(points):
        return None
    points = np.clip(points, [0, 0], [pitch_length_m, pitch_width_m])
    counts, _, _ = np.histogram2d(points[:, 1], points[:, 0], bins=(grid_xy[1], grid_xy[0]),
                                 range=((0, pitch_width_m), (0, pitch_length_m)))
    return (counts / counts.sum()).tolist()


def compute_player_analytics(
    cleaned: list[CleanedSample], sprint_speed_mps: float = 7.0,
    min_sprint_duration_s: float = 0.5, max_gap_s: float = 0.20,
    grid_xy: tuple[int, int] = (12, 8),
) -> dict:
    """Count qualifying interval bouts, never joining missing/cleaner gaps.

    A sample's speed describes the interval ending there. A None speed marks
    a cleaner segment boundary, even if the supplied max_gap_s is looser.
    Sprint distance sums actual cleaned displacement over qualifying bouts.
    """
    if any(not isfinite(v) or v <= 0 for v in (sprint_speed_mps, min_sprint_duration_s, max_gap_s)):
        raise ValueError("sprint thresholds and max_gap_s must be finite and positive")
    result = compute_track_kinematics(cleaned, max_gap_s=max_gap_s)
    heatmap = compute_player_heatmap(cleaned, grid_xy=grid_xy)
    points = [[s.clean_x_m, s.clean_y_m] for s in cleaned if _usable(s)]
    sprint_count = 0
    sprint_distance = duration = distance = 0.0

    def finish_bout() -> None:
        nonlocal sprint_count, sprint_distance, duration, distance
        if duration + 1e-12 >= min_sprint_duration_s:
            sprint_count += 1
            sprint_distance += distance
        duration = distance = 0.0

    previous = None
    for sample in cleaned:
        usable = _usable(sample)
        dt = None if previous is None else sample.timestamp_s - previous.timestamp_s
        qualifies = (usable and previous is not None and dt > 0 and dt <= max_gap_s + 1e-12 and
                     sample.speed_mps is not None and isfinite(sample.speed_mps) and
                     sample.speed_mps + 1e-12 >= sprint_speed_mps)
        if qualifies:
            duration += dt
            distance += float(np.hypot(sample.clean_x_m - previous.clean_x_m,
                                        sample.clean_y_m - previous.clean_y_m))
        else:
            finish_bout()
        previous = sample if usable else None
    finish_bout()
    result.update(sprint_count=sprint_count,
                  sprint_distance_m=sprint_distance if result["total_distance_m"] is not None else None,
                  avg_position_m=np.mean(points, axis=0).tolist() if points else None,
                  heatmap_grid=heatmap,
                  scope_note="Metrics apply strictly to the supplied observed track window, including usable ESTIMATED positions; no full-match totals or real player identity are inferred.")
    return result
