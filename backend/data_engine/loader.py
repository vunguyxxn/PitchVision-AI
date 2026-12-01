"""Streaming player tracks from pipeline JSONL, without importing CV code."""
from collections import Counter
from dataclasses import dataclass, field, replace
import json
from math import isfinite
from numbers import Integral
from pathlib import Path

SOURCES = frozenset({"OBSERVED", "ESTIMATED", "INVALID", "MISSING"})
ROLES = frozenset({"player", "goalkeeper", "referee"})


def _id(value: int, name: str) -> None:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class TrackSample:
    frame_id: int
    timestamp_s: float
    track_id: int
    role: str
    team_id: int | None
    pitch_x_m: float | None
    pitch_y_m: float | None
    position_source: str
    position_confidence: float | None

    def __post_init__(self) -> None:
        _id(self.frame_id, "frame_id")
        _id(self.track_id, "track_id")
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self.role not in ROLES or self.position_source not in SOURCES:
            raise ValueError("unsupported role or position_source")
        if self.team_id is not None:
            _id(self.team_id, "team_id")
            if self.team_id not in (0, 1):
                raise ValueError("team_id must be 0, 1 or None")
        point = (self.pitch_x_m, self.pitch_y_m)
        if self.position_source in ("MISSING", "INVALID"):
            if point != (None, None):
                raise ValueError("MISSING/INVALID requires null pitch coordinates")
        elif any(value is None or not isfinite(value) for value in point):
            raise ValueError("OBSERVED/ESTIMATED requires finite pitch coordinates")
        if self.position_confidence is not None:
            if not isfinite(self.position_confidence) or not 0 <= self.position_confidence <= 1:
                raise ValueError("position_confidence must be finite in [0, 1]")


@dataclass
class TrackSeries:
    track_id: int
    role: str
    samples: list[TrackSample] = field(default_factory=list)
    # Original observed role counts, populated by opt-in normalization only.
    role_counts: dict[str, int] = field(default_factory=dict)

    def validate(self) -> None:
        _id(self.track_id, "track_id")
        if self.role not in ROLES:
            raise ValueError("unsupported track role")
        previous = None
        for sample in self.samples:
            if sample.track_id != self.track_id or sample.role != self.role:
                raise ValueError("track identity/role must be consistent")
            if previous is not None and (sample.frame_id <= previous.frame_id or
                                         sample.timestamp_s <= previous.timestamp_s):
                raise ValueError("frame IDs and timestamps must strictly increase per track")
            previous = sample


def load_tracks_from_jsonl(jsonl_path: Path, fps: float | None = None,
                          resolve_role_flicker: bool = False) -> dict[int, TrackSeries]:
    """Keep explicit gaps/statuses; sort existing samples, never insert frames.

    fps is used ONLY if a row omits timestamp_s. Existing timestamps win.
    Duplicate track/frame observations, inconsistent roles and malformed data
    raise ValueError. Records without a track_id are skipped; ball is ignored.
    Opt-in role resolution uses all samples' majority, tie priority player >
    goalkeeper > referee. Only role fields change; original counts are retained
    in TrackSeries.role_counts. This offline normalization is not true identity.
    """
    if fps is not None and (not isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    tracks: dict[int, TrackSeries] = {}
    with Path(jsonl_path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                frame = row["frame_id"]
                _id(frame, "frame_id")
                timestamp = row.get("timestamp_s")
                if timestamp is None:
                    if "timestamp_s" in row or fps is None:
                        raise ValueError("timestamp_s required unless fps supplies an omitted timestamp")
                    timestamp = frame / fps
                if not isfinite(timestamp) or timestamp < 0:
                    raise ValueError("invalid timestamp_s")
                for player in row.get("players", []):
                    tid = player.get("track_id")
                    if tid is None:
                        continue
                    point = player.get("pitch_position")
                    if point is not None and (not isinstance(point, list) or len(point) != 2):
                        raise ValueError("pitch_position must be null or [x_m, y_m]")
                    source = player["position_source"]
                    if (row.get("calibration", {}).get("valid") is False or
                            player.get("calibration_valid") is False):
                        if point is not None or source != "MISSING":
                            raise ValueError("invalid calibration requires null/MISSING pitch position")
                    sample = TrackSample(frame, timestamp, tid, player["role"], player.get("team_id"),
                                         None if point is None else point[0],
                                         None if point is None else point[1], source,
                                         player.get("position_confidence"))
                    if tid not in tracks:
                        tracks[tid] = TrackSeries(tid, sample.role)
                    tracks[tid].samples.append(sample)
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                raise ValueError(f"JSONL line {line_number}: {error}") from error
    for series in tracks.values():
        series.samples.sort(key=lambda sample: sample.frame_id)
        if resolve_role_flicker:
            counts = Counter(sample.role for sample in series.samples)
            series.role_counts = dict(counts)
            priority = {role: i for i, role in enumerate(("player", "goalkeeper", "referee"))}
            series.role = min(counts, key=lambda role: (-counts[role], priority[role]))
            series.samples = [replace(sample, role=series.role) if sample.role != series.role else sample
                              for sample in series.samples]
        series.validate()
    return tracks
