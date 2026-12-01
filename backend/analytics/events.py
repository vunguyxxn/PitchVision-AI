"""Proximity-based possession and candidate events in an observed track window."""
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _point(value):
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError("position must be a pair")
    return tuple(float(v) for v in value) if all(isfinite(v) for v in value) else None


@dataclass(frozen=True)
class PlayerFramePos:
    track_id: int
    team_id: int | None
    x_m: float
    y_m: float


@dataclass(frozen=True)
class FramePossession:
    frame_id: int
    timestamp_s: float
    status: str
    track_id: int | None
    team_id: int | None
    ball_distance_m: float | None
    ball_position_m: tuple[float, float] | None

    def __post_init__(self):
        _integer(self.frame_id, "frame_id")
        if not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self.status not in ("CONTROLLED", "CONTESTED", "FREE_BALL", "UNKNOWN"):
            raise ValueError("unsupported possession status")
        if self.status == "CONTROLLED":
            _integer(self.track_id, "track_id")
            _integer(self.team_id, "team_id")
            if self.team_id not in (0, 1):
                raise ValueError("controlled team must be 0 or 1")
        elif self.track_id is not None or self.team_id is not None:
            raise ValueError("uncontrolled frames cannot assign an owner")
        if self.ball_distance_m is not None and (not isfinite(self.ball_distance_m) or self.ball_distance_m < 0):
            raise ValueError("ball_distance_m must be finite and nonnegative")
        if self.ball_position_m is not None:
            if _point(self.ball_position_m) is None:
                raise ValueError("ball position must be finite or None")
        if self.status != "UNKNOWN" and self.ball_position_m is None:
            raise ValueError("known possession requires a ball coordinate")


def estimate_frame_possession(frame_id: int, timestamp_s: float,
                              ball_position_m: tuple[float, float] | None,
                              players: list[PlayerFramePos], max_control_radius_m: float = 2.5,
                              contest_margin_m: float = 0.8) -> FramePossession:
    """Nearest-player heuristic, not a verified touch. Pass None for invalid/missing ball.

    Inputs must share calibrated pitch meters. Unassigned/nonfinite players
    cannot establish ownership; proximity alone does not prove possession.
    """
    if not isfinite(max_control_radius_m) or max_control_radius_m <= 0:
        raise ValueError("control radius must be finite and positive")
    if not isfinite(contest_margin_m) or contest_margin_m < 0:
        raise ValueError("contest margin must be finite and nonnegative")
    ball = _point(ball_position_m)
    if ball is None:
        return FramePossession(frame_id, timestamp_s, "UNKNOWN", None, None, None, None)
    candidates = []
    seen = set()
    for player in players:
        _integer(player.track_id, "track_id")
        if player.track_id in seen:
            raise ValueError("duplicate player track ID")
        seen.add(player.track_id)
        if player.team_id is None:
            continue
        _integer(player.team_id, "team_id")
        if player.team_id not in (0, 1):
            continue
        if isfinite(player.x_m) and isfinite(player.y_m):
            candidates.append((hypot(player.x_m - ball[0], player.y_m - ball[1]),
                               player.track_id, player.team_id))
    candidates.sort()
    nearest = candidates[0] if candidates else None
    if nearest is None or nearest[0] > max_control_radius_m:
        return FramePossession(frame_id, timestamp_s, "FREE_BALL", None, None,
                               None if nearest is None else nearest[0], ball)
    distance, track, team = nearest
    contested = any(other != team and d <= distance + contest_margin_m + 1e-12 and
                    d <= max_control_radius_m + contest_margin_m + 1e-12 for d, _, other in candidates)
    return FramePossession(frame_id, timestamp_s, "CONTESTED" if contested else "CONTROLLED",
                           None if contested else track, None if contested else team, distance, ball)


def _ordered(frames):
    for previous, current in zip(frames, frames[1:]):
        if current.frame_id <= previous.frame_id or current.timestamp_s <= previous.timestamp_s:
            raise ValueError("frame IDs and timestamps must strictly increase")


def summarize_possession(frames: list[FramePossession]) -> dict:
    _ordered(frames)
    counts = {status: sum(f.status == status for f in frames)
              for status in ("CONTROLLED", "CONTESTED", "FREE_BALL", "UNKNOWN")}
    teams = [sum(f.status == "CONTROLLED" and f.team_id == team for f in frames) for team in (0, 1)]
    controlled = counts["CONTROLLED"]
    return dict(total_frames=len(frames), controlled_frames=controlled, team0_frames=teams[0], team1_frames=teams[1],
                contested_frames=counts["CONTESTED"], free_ball_frames=counts["FREE_BALL"], unknown_frames=counts["UNKNOWN"],
                team0_share_of_controlled_pct=100 * teams[0] / controlled if controlled else None,
                team1_share_of_controlled_pct=100 * teams[1] / controlled if controlled else None,
                known_ball_rate_pct=100 * (len(frames) - counts["UNKNOWN"]) / len(frames) if frames else None,
                scope_note="Frame-weighted proximity possession in the supplied observed window only; not verified touches, full-match possession or real player identities.")


@dataclass(frozen=True)
class BallEvent:
    event_type: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    from_track_id: int
    to_track_id: int
    from_team_id: int
    to_team_id: int
    team_id: int | None
    distance_m: float | None
    confidence: float
    release_position_m: tuple[float, float] | None = None
    reception_position_m: tuple[float, float] | None = None
    scope_note: str = "Candidate transfer between stable proximity-control spells in this observed window; not a verified pass/touch or real player identity."
    confidence_note: str = "Heuristic support score from stable hold lengths; not a calibrated event probability."

    def __post_init__(self):
        if self.event_type not in ("PASS", "TURNOVER"):
            raise ValueError("unsupported event_type")
        for name in ("start_frame", "end_frame", "from_track_id", "to_track_id", "from_team_id", "to_team_id"):
            _integer(getattr(self, name), name)
        if self.end_frame <= self.start_frame or not all(isfinite(t) and t >= 0 for t in (self.start_time_s, self.end_time_s)) or self.end_time_s <= self.start_time_s:
            raise ValueError("event bounds must strictly increase")
        if self.from_team_id not in (0, 1) or self.to_team_id not in (0, 1) or self.from_track_id == self.to_track_id:
            raise ValueError("event needs distinct tracks and binary teams")
        same = self.from_team_id == self.to_team_id
        if (self.event_type == "PASS") != same or self.team_id != (self.from_team_id if same else self.to_team_id):
            raise ValueError("event type/team assignment is inconsistent")
        if not isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        if self.distance_m is not None and (not isfinite(self.distance_m) or self.distance_m < 0):
            raise ValueError("distance must be finite and nonnegative")


def detect_ball_events(frames: list[FramePossession], min_hold_frames: int = 3,
                       max_transfer_gap_s: float = 3.0, max_ball_speed_mps: float = 40.0,
                       min_pass_distance_m: float = 1.5) -> list[BallEvent]:
    """Unknown ball or unrecorded frames are evidence barriers, not flight.

    Known FREE_BALL/CONTESTED frames may link stable spells within the gap
    limit. Short controlled touches are ignored without assigning them events.
    Bounds refer to exact release/reception samples, not whole spell spans.
    Finite endpoint displacement/time must be <= max_ball_speed_mps. PASS
    additionally requires min_pass_distance_m; close TURNOVER remains allowed.
    A rejected transfer still advances spell history, never skipping over it
    to fabricate a transfer to a later owner. Endpoint speed is a gate, not a
    validated full ball-flight trajectory.
    """
    _integer(min_hold_frames, "min_hold_frames", 1)
    if not isfinite(max_transfer_gap_s) or max_transfer_gap_s <= 0:
        raise ValueError("max_transfer_gap_s must be finite and positive")
    if not isfinite(max_ball_speed_mps) or max_ball_speed_mps <= 0:
        raise ValueError("max_ball_speed_mps must be finite and positive")
    if not isfinite(min_pass_distance_m) or min_pass_distance_m < 0:
        raise ValueError("min_pass_distance_m must be finite and nonnegative")
    _ordered(frames)
    events = []
    previous_spell = None
    spell = []

    def finish():
        nonlocal previous_spell, spell
        if len(spell) >= min_hold_frames:
            if previous_spell is not None:
                release, reception = previous_spell[-1], spell[0]
                if (release.track_id != reception.track_id and
                        reception.timestamp_s - release.timestamp_s <= max_transfer_gap_s + 1e-12):
                    same = release.team_id == reception.team_id
                    a, b = release.ball_position_m, reception.ball_position_m
                    distance = None if a is None or b is None else hypot(b[0] - a[0], b[1] - a[1])
                    dt = reception.timestamp_s - release.timestamp_s
                    accepted = (distance is None or (isfinite(distance) and
                        distance / dt <= max_ball_speed_mps + 1e-12 and
                        (not same or distance + 1e-12 >= min_pass_distance_m)))
                    if accepted:
                        events.append(BallEvent("PASS" if same else "TURNOVER", release.frame_id,
                            reception.frame_id, release.timestamp_s, reception.timestamp_s,
                            release.track_id, reception.track_id, release.team_id, reception.team_id,
                            release.team_id if same else reception.team_id, distance,
                            min(len(previous_spell), len(spell)) / (min(len(previous_spell), len(spell)) + min_hold_frames),
                            a, b))
            previous_spell = spell
        spell = []

    previous_frame = None
    for frame in frames:
        if previous_frame is not None and (frame.frame_id != previous_frame.frame_id + 1 or
                frame.timestamp_s - previous_frame.timestamp_s > max_transfer_gap_s):
            finish()
            previous_spell = None
        if frame.status == "UNKNOWN":
            finish()
            previous_spell = None
        elif frame.status == "CONTROLLED":
            if spell and (frame.track_id, frame.team_id) != (spell[-1].track_id, spell[-1].team_id):
                finish()
            spell.append(frame)
        else:
            finish()
        previous_frame = frame
    finish()
    return events
