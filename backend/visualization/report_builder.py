"""JSON report assembly over existing CPU track and analytics interfaces."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from backend.data_engine import load_tracks_from_jsonl, clean_track_trajectory
from backend.analytics import (compute_player_analytics, compute_player_heatmap, compute_frame_team_shape,
    aggregate_team_shapes, compute_team_lines, compute_voronoi_space_control, PlayerFramePos,
    estimate_frame_possession, summarize_possession, detect_ball_events, build_passing_network)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def build_match_report(frames_jsonl_path: Path, run_summary_path: Path | None = None) -> dict:
    """Track-window report, not full-match statistics. No media/model loading.

    Spatial and possession inputs use cleaned outfield points; all calibration
    failures remain unknown. Team attack direction is not inferred, so line
    summaries use an explicitly documented +X reference axis for both teams.
    """
    summary = {} if run_summary_path is None else json.loads(Path(run_summary_path).read_text(encoding="utf-8"))
    length, width = summary.get("pitch_length_m", 105.), summary.get("pitch_width_m", 68.)
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not np.isfinite(v) or v <= 0 for v in (length, width)):
        raise ValueError("summary pitch dimensions must be finite and positive")
    tracks = load_tracks_from_jsonl(frames_jsonl_path, resolve_role_flicker=True)
    role_flicker_tracks_count = sum(len(series.role_counts) > 1 for series in tracks.values())
    players, by_frame = {}, {}
    notes = {"Metrics cover only the supplied track window, not full-match totals or real player identities.",
             f"Reference pitch {length:g} x {width:g} m; dimensions are assumptions unless independently measured.",
             "Player distance/speed use causal EMA-cleaned paths; smoothing attenuates displacement.",
             "Usable ESTIMATED positions are included, not promoted to observed detections or verified actions.",
             "Team lines use +X as a reference axis for both teams; actual attack direction is unknown.",
             "Missing/invalid calibration is excluded; no frames or coordinates are interpolated."}
    notes.add(f"role_flicker_tracks_count={role_flicker_tracks_count}: offline majority-role normalization "
              "preserves source track IDs; ties prefer player > goalkeeper > referee. "
              "Original role counts are recorded; normalization does not establish true identity/role.")
    notes.add("Candidate transfers with finite endpoints are rejected above 40 m/s; same-team PASS "
              "requires at least 1.5 m. These gates do not verify touches or ball trajectories.")
    for tid, series in sorted(tracks.items()):
        cleaned = clean_track_trajectory(series)
        for sample in cleaned:
            by_frame.setdefault(sample.frame_id, []).append(sample)
        if series.role not in ("player", "goalkeeper"):
            continue
        metrics = compute_player_analytics(cleaned)
        metrics["heatmap_grid"] = compute_player_heatmap(cleaned, pitch_length_m=length, pitch_width_m=width)
        metrics["pitch_assumption_note"] = f"Reference pitch {length:g} x {width:g} m; not measured stadium geometry."
        players[str(tid)] = dict(track_id=tid, role=series.role,
            original_role_counts=series.role_counts,
            team_ids_seen=sorted({s.team_id for s in series.samples if s.team_id is not None}),
            analytics=metrics)
        notes.update(v for k, v in metrics.items() if k.endswith("note"))
    shapes = {team: [] for team in (0, 1)}
    lines = {team: [] for team in (0, 1)}
    possession, voronoi, statuses = [], [], Counter()
    previous = None
    frame_count = 0
    start_time = end_time = None
    with Path(frames_jsonl_path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            frame, timestamp = row["frame_id"], row["timestamp_s"]
            if previous is not None and (frame <= previous[0] or timestamp <= previous[1]):
                raise ValueError("report JSONL frames/timestamps must strictly increase")
            previous = (frame, timestamp)
            frame_count += 1
            if start_time is None:
                start_time = timestamp
            end_time = timestamp
            calibration = row.get("calibration") or {}
            valid = calibration.get("valid") is True
            statuses[calibration.get("status", "MISSING")] += 1
            usable = [s for s in by_frame.get(frame, []) if valid and s.role == "player" and
                      s.team_id in (0, 1) and not s.is_outlier and s.clean_source in ("OBSERVED", "ESTIMATED") and
                      s.clean_x_m is not None and s.clean_y_m is not None and
                      np.isfinite([s.clean_x_m, s.clean_y_m]).all()]
            positions = {team: np.array([[s.clean_x_m, s.clean_y_m] for s in usable if s.team_id == team]).reshape(-1, 2)
                         for team in (0, 1)}
            for team in (0, 1):
                shape = compute_frame_team_shape(positions[team])
                shapes[team].append(shape)
                result = compute_team_lines(positions[team])
                if result.valid:
                    lines[team].append(result)
                notes.update((shape.__class__.__name__ + ": visible outfield players only.", result.visibility_note))
            partition = compute_voronoi_space_control(positions[0], positions[1], pitch_length_m=length, pitch_width_m=width)
            notes.add(partition.method_note)
            if partition.valid:
                voronoi.append(partition)
            ball = row.get("ball") or {}
            point = ball.get("pitch_position") if valid and ball.get("position_source") in ("OBSERVED", "ESTIMATED") else None
            if point is not None and (np.asarray(point).shape != (2,) or not np.isfinite(point).all()):
                point = None
            possession.append(estimate_frame_possession(frame, timestamp, point,
                [PlayerFramePos(s.track_id, s.team_id, s.clean_x_m, s.clean_y_m) for s in usable]))
    teams = {}
    for team in (0, 1):
        aggregate = aggregate_team_shapes(shapes[team])
        notes.add(aggregate["visibility_note"])
        teams[str(team)] = aggregate
    team_lines = {}
    for team in (0, 1):
        team_lines[str(team)] = dict(valid_frames=len(lines[team]), reference_attack_direction=1,
            **{"median_"+key: float(np.median([getattr(s, key) for s in lines[team]])) if lines[team] else None
               for key in ("defensive_line_x_m", "midfield_x_m", "attacking_line_x_m", "block_depth_m")})
    possession_summary = summarize_possession(possession)
    notes.add(possession_summary["scope_note"])
    events = detect_ball_events(possession)
    for event in events:
        notes.update((event.scope_note, event.confidence_note))
    networks = {str(team): build_passing_network(events, team) for team in (0, 1)}
    notes.update(network["scope_note"] for network in networks.values())
    report = dict(schema_version=1, source_jsonl=str(Path(frames_jsonl_path)),
        pitch_dimensions_m=dict(length=length, width=width),
        summary_meta=dict(frame_count=frame_count, start_time_s=start_time, end_time_s=end_time,
                          role_flicker_tracks_count=role_flicker_tracks_count,
                          role_resolution={str(tid): dict(resolved_role=series.role, original_role_counts=series.role_counts)
                                           for tid, series in sorted(tracks.items()) if len(series.role_counts) > 1},
                          calibration_status_counts=dict(statuses), run_summary=summary),
        players=players, teams=teams,
        tactical_spatial=dict(team_lines=team_lines, voronoi=dict(valid_frames=len(voronoi),
            team0_mean_share=float(np.mean([v.team0_share for v in voronoi])) if voronoi else None,
            team1_mean_share=float(np.mean([v.team1_share for v in voronoi])) if voronoi else None)),
        possession=possession_summary, events=[asdict(event) for event in events],
        passing_networks=networks, honesty_notes=sorted(notes))
    report = _json_safe(report)
    json.dumps(report, allow_nan=False)
    return report


def save_match_report(report: dict, output_json_path: Path) -> Path:
    """Strict JSON: reject nonfinite/custom values before creating the output."""
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(output_json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path
