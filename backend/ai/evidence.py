"""Deterministic extraction from report numbers; Python standard library only."""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Any


@dataclass(frozen=True)
class EvidenceClaim:
    category: str
    statement: str
    metrics: dict[str, Any]
    timestamps_s: list[float]
    confidence: str
    limitations: list[str]


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _positive(value):
    return _number(value) and value > 0


def _confidence(count, coverage=None):
    # Support quality, not correctness probability. Missing coverage never HIGH.
    if _number(coverage) and coverage >= 90 and _number(count) and count >= 30:
        return "HIGH"
    if _number(count) and count >= 3 and (coverage is None or (_number(coverage) and coverage >= 50)):
        return "MEDIUM"
    return "LOW"


def extract_evidence_claims(report: dict) -> list[EvidenceClaim]:
    """Skip unsupported/null measures; keep exact report values.

    Confidence grades measure support coverage/sample count, never calibrated
    spatial accuracy or event truth. Claims include only this report window.
    """
    if not isinstance(report, dict):
        raise ValueError("report must be a dict")
    meta = _mapping(report.get("summary_meta"))
    start, end = meta.get("start_time_s"), meta.get("end_time_s")
    window = [start, end] if _number(start) and _number(end) and 0 <= start <= end else []
    common = ["Observed track window only; no full-match totals or real player identities.",
              "Confidence describes evidence support, not verified accuracy; calibration errors and estimated coordinates remain possible."]
    notes = report.get("honesty_notes")
    if isinstance(notes, list):
        common.extend(note for note in notes if isinstance(note, str))
    claims = []

    def add(category, statement, metrics, count, coverage=None, limits=(), times=None):
        claims.append(EvidenceClaim(category, statement, deepcopy(metrics),
            list(window if times is None else times), _confidence(count, coverage),
            list(dict.fromkeys(common + list(limits)))))

    if _positive(meta.get("frame_count")):
        metrics = {key: deepcopy(meta[key]) for key in
                   ("frame_count", "start_time_s", "end_time_s", "calibration_status_counts") if key in meta}
        add("data_quality", "Reported observation window and calibration status counts.", metrics,
            meta["frame_count"], limits=("Status counts describe acceptance/availability, not ground-truth calibration accuracy.",))
    possession = _mapping(report.get("possession"))
    if _positive(possession.get("controlled_frames")):
        values = {key: possession[key] for key in ("controlled_frames", "team0_frames", "team1_frames",
            "team0_share_of_controlled_pct", "team1_share_of_controlled_pct", "known_ball_rate_pct",
            "contested_frames", "free_ball_frames", "unknown_frames") if _number(possession.get(key))}
        add("possession", "Reported proximity-based possession among controlled frames.", values,
            possession["controlled_frames"], possession.get("known_ball_rate_pct"),
            ("Proximity is not a verified touch; controlled-share denominator excludes free/contested/unknown frames.",))
    for team_id, raw in sorted(_mapping(report.get("teams")).items(), key=lambda item: str(item[0])):
        team = _mapping(raw)
        if not _positive(team.get("valid_frames")):
            continue
        values = {key: team[key] for key in ("median_width_m", "median_length_m", "median_compactness_m",
                                            "median_convex_hull_area_m2") if _number(team.get(key))}
        if values:
            values.update(team_id=team_id, valid_frames=team["valid_frames"])
            if _number(team.get("valid_frame_rate_pct")):
                values["valid_frame_rate_pct"] = team["valid_frame_rate_pct"]
            add("team_shape", "Reported median geometry of visible team players.", values,
                team["valid_frames"], team.get("valid_frame_rate_pct"),
                ("Partial broadcast visibility; no full-team formation or unseen player positions inferred.",))
    spatial = _mapping(report.get("tactical_spatial"))
    voronoi = _mapping(spatial.get("voronoi"))
    if _positive(voronoi.get("valid_frames")):
        values = {key: voronoi[key] for key in ("team0_mean_share", "team1_mean_share") if _number(voronoi.get(key))}
        if values:
            values.update(method="voronoi", valid_frames=voronoi["valid_frames"])
            add("spatial", "Reported geometric Voronoi shares of visible players.", values, voronoi["valid_frames"],
                limits=("Geometric nearest-player Voronoi partition, not velocity-based Pitch Control.",))
    for team_id, raw in sorted(_mapping(spatial.get("team_lines")).items(), key=lambda item: str(item[0])):
        lines = _mapping(raw)
        if not _positive(lines.get("valid_frames")):
            continue
        values = {key: lines[key] for key in ("median_defensive_line_x_m", "median_midfield_x_m",
            "median_attacking_line_x_m", "median_block_depth_m", "reference_attack_direction") if _number(lines.get(key))}
        if any(key.startswith("median_") for key in values):
            values.update(method="team_lines", team_id=team_id, valid_frames=lines["valid_frames"])
            add("spatial", "Reported visible-player longitudinal line medians.", values, lines["valid_frames"],
                limits=("+X reference axis unless explicitly supplied otherwise; not an inferred real attack direction or formation.",))
    candidates = []
    for key, raw in _mapping(report.get("players")).items():
        player = _mapping(raw)
        metrics = _mapping(player.get("analytics"))
        if _number(metrics.get("total_distance_m")) and metrics["total_distance_m"] >= 0 and _positive(metrics.get("valid_samples")):
            candidates.append((key, player, metrics))
    # Top five by measured window distance, deterministic ID tie-break.
    for key, player, metrics in sorted(candidates, key=lambda item: (-item[2]["total_distance_m"], str(item[0])))[:5]:
        values = {name: metrics[name] for name in ("total_distance_m", "max_speed_mps", "sprint_count",
            "valid_samples", "estimated_samples", "missing_samples", "outlier_samples", "observed_duration_s") if _number(metrics.get(name))}
        values["track_id"] = player.get("track_id", key)
        add("player_workload", "Reported workload of a top observed track by window distance.", values,
            metrics["valid_samples"], limits=("Track ID is NOT a real player identity; EMA smoothing and observation gaps affect workload totals.",))
    events = report.get("events")
    for event in events if isinstance(events, list) else []:
        event = _mapping(event)
        if event.get("event_type") not in ("PASS", "TURNOVER"):
            continue
        required = ("start_frame", "end_frame", "start_time_s", "end_time_s", "from_track_id",
                    "to_track_id", "from_team_id", "to_team_id", "team_id", "confidence")
        if not all(_number(event.get(key)) for key in required):
            continue
        if not (0 <= event["start_time_s"] < event["end_time_s"] and
                0 <= event["start_frame"] < event["end_frame"] and 0 <= event["confidence"] <= 1):
            continue
        values = {key: event[key] for key in required}
        values["event_type"] = event["event_type"]
        for key in ("distance_m", "release_position_m", "reception_position_m"):
            if key in event:
                values[key] = deepcopy(event[key])
        add("events", "Reported candidate " + event["event_type"] + " between stable proximity-control spells.",
            values, 1, limits=("Candidate transfer only, not a verified pass/touch; input confidence is a heuristic, not a probability.",),
            times=[event["start_time_s"], event["end_time_s"]])
    return claims
