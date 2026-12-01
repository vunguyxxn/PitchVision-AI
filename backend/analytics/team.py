"""Visible outfield-player geometry using NumPy and monotone-chain hulls."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class TeamFrameShape:
    valid: bool
    player_count: int
    centroid_m: tuple[float, float] | None
    width_m: float | None
    length_m: float | None
    compactness_m: float | None
    convex_hull_area_m2: float | None
    min_x_m: float | None
    max_x_m: float | None


def _hull_area(points: np.ndarray) -> float:
    # np.unique gives lexicographic x/y ordering and removes hull duplicates.
    ordered = np.unique(points, axis=0)
    if len(ordered) < 3:
        return 0.0

    def cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def chain(sequence):
        hull = []
        for point in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], point) <= 0:
                hull.pop()
            hull.append(point)
        return hull

    hull = np.asarray(chain(ordered)[:-1] + chain(ordered[::-1])[:-1])
    if len(hull) < 3:
        return 0.0
    # Translate before shoelace to reduce cancellation from coordinate offsets.
    hull = hull - hull[0]
    return float(abs(np.sum(hull[:, 0] * np.roll(hull[:, 1], -1) -
                            hull[:, 1] * np.roll(hull[:, 0], -1))) / 2)


def compute_frame_team_shape(positions_m: np.ndarray, min_players: int = 4) -> TeamFrameShape:
    """Caller supplies only outfield members of one team in consistent meters.

    Count finite rows as visible players; duplicate positions still represent
    input players, while duplicate points are removed for hull construction.
    Default visibility threshold is four; no unseen players are inferred.
    """
    if not isinstance(min_players, Integral) or isinstance(min_players, (bool, np.bool_)) or min_players < 1:
        raise ValueError("min_players must be a positive integer")
    points = np.asarray(positions_m, dtype=float)
    if points.ndim == 1 and points.size == 0:
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("positions_m must have shape (N, 2)")
    points = points[np.isfinite(points).all(axis=1)]
    count = len(points)
    if count < min_players:
        return TeamFrameShape(False, count, None, None, None, None, None, None, None)
    centroid = points.mean(axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    return TeamFrameShape(True, count, tuple(float(v) for v in centroid),
                          float(high[1] - low[1]), float(high[0] - low[0]),
                          float(np.hypot(*(points - centroid).T).mean()), _hull_area(points),
                          float(low[0]), float(high[0]))


def aggregate_team_shapes(shapes: list[TeamFrameShape]) -> dict:
    """Equal weight per valid frame; no temporal interpolation or formations."""
    valid = [shape for shape in shapes if shape.valid]
    total, count = len(shapes), len(valid)
    result = dict(total_frames=total, valid_frames=count,
                  valid_frame_rate_pct=100 * count / total if total else None,
                  visibility_note="Broadcast camera geometry covers only in-frame visible outfield players; it does not establish a full-team formation or unseen player positions.")
    for name in ("width_m", "length_m", "compactness_m", "convex_hull_area_m2"):
        values = [getattr(shape, name) for shape in valid]
        if any(value is None or not np.isfinite(value) or value < 0 for value in values):
            raise ValueError("valid team frames must contain finite nonnegative geometry")
        result["mean_" + name] = float(np.mean(values)) if values else None
        result["median_" + name] = float(np.median(values)) if values else None
    return result
