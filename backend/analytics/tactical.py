"""Visible-player geometric partitions, longitudinal lines and candidate pass graph."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .events import BallEvent


def _positive_int(value, name):
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _positions(values):
    points = np.asarray(values, dtype=float)
    if points.ndim == 1 and points.size == 0:
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("positions must have shape (N, 2)")
    return points[np.isfinite(points).all(axis=1)]


@dataclass(frozen=True)
class VoronoiSpaceResult:
    valid: bool
    team0_share: float | None
    team1_share: float | None
    grid_owner: list[list[int]] | None
    team0_count: int
    team1_count: int
    method_note: str


def compute_voronoi_space_control(team0_positions_m: np.ndarray, team1_positions_m: np.ndarray,
    grid_xy: tuple[int, int] = (21, 14), pitch_length_m: float = 105.0,
    pitch_width_m: float = 68.0, min_players_per_team: int = 3) -> VoronoiSpaceResult:
    """Cell-center nearest-player partition. Ties stay -1 and split share equally."""
    _positive_int(min_players_per_team, "min_players_per_team")
    if len(grid_xy) != 2:
        raise ValueError("grid_xy needs x/y sizes")
    for size in grid_xy:
        _positive_int(size, "grid size")
    if any(not np.isfinite(v) or v <= 0 for v in (pitch_length_m, pitch_width_m)):
        raise ValueError("pitch dimensions must be finite and positive")
    teams = [_positions(team0_positions_m), _positions(team1_positions_m)]
    note = "Geometric nearest-player Voronoi partition over visible players; not velocity-based Pitch Control. Cell-center area approximation; exact ties split shares equally."
    if any(len(team) < min_players_per_team for team in teams):
        return VoronoiSpaceResult(False, None, None, None, len(teams[0]), len(teams[1]), note)
    x = (np.arange(grid_xy[0]) + .5) * pitch_length_m / grid_xy[0]
    y = (np.arange(grid_xy[1]) + .5) * pitch_width_m / grid_xy[1]
    xx, yy = np.meshgrid(x, y)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    distances = [np.hypot(centers[:, None, 0] - team[None, :, 0],
                          centers[:, None, 1] - team[None, :, 1]).min(axis=1) for team in teams]
    owners = np.where(distances[0] < distances[1], 0, np.where(distances[1] < distances[0], 1, -1))
    ties = np.count_nonzero(owners == -1)
    shares = [(np.count_nonzero(owners == team) + ties / 2) / len(owners) for team in (0, 1)]
    return VoronoiSpaceResult(True, float(shares[0]), float(shares[1]),
                              owners.reshape(grid_xy[1], grid_xy[0]).tolist(), len(teams[0]), len(teams[1]), note)


@dataclass(frozen=True)
class TeamLinesResult:
    valid: bool
    player_count: int
    defensive_line_x_m: float | None
    midfield_x_m: float | None
    attacking_line_x_m: float | None
    block_depth_m: float | None
    visibility_note: str


def compute_team_lines(positions_m: np.ndarray, attack_direction: int = 1,
                       min_players: int = 4) -> TeamLinesResult:
    _positive_int(min_players, "min_players")
    if isinstance(attack_direction, (bool, np.bool_)) or not isinstance(attack_direction, Integral) or attack_direction not in (-1, 1):
        raise ValueError("attack_direction must be +1 or -1")
    points = _positions(positions_m)
    note = "Longitudinal percentiles of visible in-frame outfield players only; no full-team formation or unseen positions inferred."
    if len(points) < min_players:
        return TeamLinesResult(False, len(points), None, None, None, None, note)
    lines = np.percentile(points[:, 0] * attack_direction, [10, 50, 90]) * attack_direction
    return TeamLinesResult(True, len(points), *(float(v) for v in lines), float(abs(lines[2] - lines[0])), note)


def build_passing_network(events: list[BallEvent], team_id: int) -> dict:
    if isinstance(team_id, bool) or not isinstance(team_id, Integral) or team_id not in (0, 1):
        raise ValueError("team_id must be 0 or 1")
    passes = [event for event in events if event.event_type == "PASS" and event.team_id == team_id]
    nodes, pairs = {}, {}
    for event in passes:
        for track in (event.from_track_id, event.to_track_id):
            nodes.setdefault(track, dict(passes_made=0, passes_received=0))
        nodes[event.from_track_id]["passes_made"] += 1
        nodes[event.to_track_id]["passes_received"] += 1
        pairs.setdefault((event.from_track_id, event.to_track_id), []).append(event.distance_m)
    edges = []
    for (sender, receiver), distances in sorted(pairs.items()):
        known = [value for value in distances if value is not None]
        edges.append(dict(from_track_id=sender, to_track_id=receiver, count=len(distances),
                          mean_distance_m=float(np.mean(known)) if known else None))
    return dict(team_id=int(team_id), total_passes=len(passes), nodes=dict(sorted(nodes.items())), edges=edges,
                scope_note="Candidate PASS graph in the supplied observed window; track IDs are not real player identities and missing evidence is not a verified pass.")
