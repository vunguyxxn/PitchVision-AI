"""CPU-only binary team consensus, collapse gating and goalkeeper assignment."""
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Integral

import numpy as np


def _integer(value: int, name: str, minimum: int = 0) -> int:
    if not isinstance(value, Integral) or isinstance(value, (bool, np.bool_)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _team_id(value: object) -> int | None:
    # Invalid / UNKNOWN predictions never count as votes or collapse evidence.
    if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value in (0, 1):
        return int(value)
    return None


def _ratio(value: float, name: str, minimum: float) -> float:
    if not np.isfinite(value) or not minimum <= value <= 1:
        raise ValueError(f"{name} must be in [{minimum}, 1]")
    return float(value)


def detect_frame_collapse(
    frame_predictions: Iterable[int | None],
    min_players: int = 8,
    max_single_cluster_ratio: float = 0.90,
) -> bool:
    """Gate raw OUTFIELD binary predictions, excluding missing/invalid values.

    Pass the full available raw frame batch, never cached voted labels. A small
    batch below min_players cannot establish collapse and returns False.
    """
    minimum = _integer(min_players, "min_players", 1)
    threshold = _ratio(max_single_cluster_ratio, "max_single_cluster_ratio", 0.5)
    votes = [team for value in frame_predictions if (team := _team_id(value)) is not None]
    if len(votes) < minimum:
        return False
    zeros = votes.count(0)
    return max(zeros, len(votes) - zeros) / len(votes) >= threshold


@dataclass(frozen=True)
class TrackTeamState:
    team_id: int | None
    locked: bool
    vote_count: int
    confidence: float | None


@dataclass
class _TrackHistory:
    votes: deque[int]
    last_vote_frame: int


class TrackTeamVoter:
    """Sliding-window majority for one stream and one stable binary classifier.

    Confidence is the dominant vote fraction, not a model probability. Queries
    do not mutate state. Accepted refresh votes may unlock/relabel a track if
    its current window no longer satisfies the thresholds. Reset on ID reuse,
    new video, or classifier refit/cluster permutation. IDs must be nonnegative
    integers, updates strictly increase frame_id, one observation per ID/frame.
    """

    def __init__(
        self,
        window_size: int = 30,
        min_votes_for_label: int = 3,
        min_majority_ratio: float = 0.60,
        min_votes_to_lock: int = 8,
        lock_majority_ratio: float = 0.80,
        refresh_interval_frames: int | None = 150,
        collapse_min_players: int = 8,
        collapse_max_single_cluster_ratio: float = 0.90,
    ) -> None:
        self.window_size = _integer(window_size, "window_size", 1)
        self.min_votes_for_label = _integer(min_votes_for_label, "min_votes_for_label", 1)
        self.min_votes_to_lock = _integer(min_votes_to_lock, "min_votes_to_lock", 1)
        self.min_majority_ratio = _ratio(min_majority_ratio, "min_majority_ratio", 0.5)
        self.lock_majority_ratio = _ratio(lock_majority_ratio, "lock_majority_ratio", 0.5)
        if not self.min_votes_for_label <= self.min_votes_to_lock <= self.window_size:
            raise ValueError("require min_votes_for_label <= min_votes_to_lock <= window_size")
        if self.lock_majority_ratio < self.min_majority_ratio:
            raise ValueError("lock_majority_ratio must be >= min_majority_ratio")
        self.refresh_interval_frames = (None if refresh_interval_frames is None else
                                        _integer(refresh_interval_frames, "refresh_interval_frames", 1))
        self.collapse_min_players = _integer(collapse_min_players, "collapse_min_players", 1)
        self.collapse_max_single_cluster_ratio = _ratio(
            collapse_max_single_cluster_ratio, "collapse_max_single_cluster_ratio", 0.5)
        self.reset()

    def reset(self, track_id: int | None = None) -> None:
        """Clear one retired/reused ID, or all stream state including frame order."""
        if track_id is None:
            self._tracks: dict[int, _TrackHistory] = {}
            self._last_frame_id: int | None = None
        else:
            self._tracks.pop(_integer(track_id, "track_id"), None)

    def get_team_status(self, track_id: int) -> TrackTeamState:
        history = self._tracks.get(_integer(track_id, "track_id"))
        if history is None or not history.votes:
            return TrackTeamState(None, False, 0, None)
        total = len(history.votes)
        zeros = history.votes.count(0)
        ones = total - zeros
        share = max(zeros, ones) / total
        team = None
        if zeros != ones and total >= self.min_votes_for_label and share >= self.min_majority_ratio:
            team = 0 if zeros > ones else 1
        locked = (team is not None and total >= self.min_votes_to_lock and share >= self.lock_majority_ratio)
        return TrackTeamState(team, locked, total, share)

    def needs_classification(self, track_id: int, frame_id: int) -> bool:
        track = _integer(track_id, "track_id")
        frame = _integer(frame_id, "frame_id")
        history = self._tracks.get(track)
        if history is not None and frame < history.last_vote_frame:
            raise ValueError("query frame_id precedes the track's last accepted vote")
        if not self.get_team_status(track).locked:
            return True
        return (self.refresh_interval_frames is not None and
                frame - history.last_vote_frame >= self.refresh_interval_frames)

    def update_frame(
        self, frame_id: int, track_ids: Iterable[int], raw_team_ids: Iterable[int | None],
    ) -> dict[int, int | None]:
        """Atomically reject collapsed frames; preserve all existing track votes.

        Include visible but skipped tracks with raw_team_id=None to retrieve
        their cached consensus. Invalid labels do not create/refresh history.
        Collapse and failed classifications remain due for retry. Callers must
        supply outfield players only, never goalkeeper/referee predictions.
        """
        frame = _integer(frame_id, "frame_id")
        tracks = [_integer(track, "track_id") for track in track_ids]
        raw = list(raw_team_ids)
        if len(tracks) != len(raw):
            raise ValueError("track_ids and raw_team_ids must have matching lengths")
        if len(set(tracks)) != len(tracks):
            raise ValueError("duplicate track_id in the same frame")
        if self._last_frame_id is not None and frame <= self._last_frame_id:
            raise ValueError("update_frame frame_id must strictly increase")
        collapsed = detect_frame_collapse(raw, self.collapse_min_players,
                                          self.collapse_max_single_cluster_ratio)
        if not collapsed:
            for track, prediction in zip(tracks, raw):
                team = _team_id(prediction)
                if team is None:
                    continue
                if track not in self._tracks:
                    self._tracks[track] = _TrackHistory(deque(maxlen=self.window_size), frame)
                history = self._tracks[track]
                history.votes.append(team)
                history.last_vote_frame = frame
        self._last_frame_id = frame
        return {track: self.get_team_status(track).team_id for track in tracks}


def _positions(values: np.ndarray) -> np.ndarray:
    positions = np.asarray(values, dtype=np.float64)
    if positions.size == 0 and positions.ndim == 1:
        positions = positions.reshape(0, 2)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("team positions must have shape (N, 2)")
    return positions[np.isfinite(positions).all(axis=1)]


def resolve_goalkeeper_team(
    gk_pos: np.ndarray,
    team0_positions: np.ndarray,
    team1_positions: np.ndarray,
    margin_ratio: float = 1.15,
) -> int | None:
    """Use nearest centroid only with a STRICT distance advantage > margin_ratio.

    Prefer calibrated pitch coordinates; all inputs must share a coordinate
    system and units. Pixel coordinates are allowed when pitch is unavailable.
    Both teams need finite players. No positional fallback or guessed identity.
    """
    if not np.isfinite(margin_ratio) or margin_ratio < 1:
        raise ValueError("margin_ratio must be finite and >= 1")
    goalkeeper = np.asarray(gk_pos, dtype=np.float64)
    if goalkeeper.shape != (2,):
        raise ValueError("gk_pos must have shape (2,)")
    teams = (_positions(team0_positions), _positions(team1_positions))
    if not np.isfinite(goalkeeper).all() or any(len(team) == 0 for team in teams):
        return None
    distances = [float(np.linalg.norm(team.mean(axis=0) - goalkeeper)) for team in teams]
    if not np.isfinite(distances).all():
        return None
    near = int(distances[1] < distances[0])
    return near if distances[1 - near] > margin_ratio * distances[near] else None
