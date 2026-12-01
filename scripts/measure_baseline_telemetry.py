"""Measure quantitative Phase 01 baseline telemetry using exact upstream models & primitives.

Read-only with respect to upstream Roboflow Sports (no upstream code modified).
Computes honest, unfabricated coverage, tracking fragmentation, team consistency,
keypoint counts, homography success, reprojection error, and out-of-pitch projection rates.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.config import detect_device, load_config, resolve_model  # noqa: E402
from scripts.soccertrack_utils import write_json  # noqa: E402

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3
PITCH_MARGIN_CM = 200.0  # 2 m margin around upstream 12000x7000 cm pitch


def evaluate_clip(video: Path, device: str, stride_ball: int = 1) -> dict:
    from ultralytics import YOLO
    import sports.common.team as team_mod
    from sports.common.ball import BallTracker
    from sports.common.team import TeamClassifier
    from sports.common.view import ViewTransformer
    from sports.configs.soccer import SoccerPitchConfiguration

    cfg = load_config()
    p_path = str(resolve_model(cfg, 'player'))
    b_path = str(resolve_model(cfg, 'ball'))
    k_path = str(resolve_model(cfg, 'pitch'))
    t_path = str(resolve_model(cfg, 'team_features'))
    team_mod.SIGLIP_MODEL_PATH = t_path

    player_model = YOLO(p_path).to(device)
    ball_model = YOLO(b_path).to(device)
    pitch_model = YOLO(k_path).to(device)
    pitch_cfg = SoccerPitchConfiguration()
    pitch_vertices = np.array(pitch_cfg.vertices, dtype=np.float32)

    t0 = time.perf_counter()

    # Pass 1: collect player crops with upstream STRIDE=60 to fit TeamClassifier identically
    crops = []
    for frame in sv.get_video_frames_generator(str(video), stride=60):
        res = player_model(frame, imgsz=1280, verbose=False)[0]
        det = sv.Detections.from_ultralytics(res)
        pl = det[det.class_id == PLAYER_CLASS_ID]
        for xyxy in pl.xyxy:
            c = sv.crop_image(frame, xyxy)
            if c.size != 0:
                crops.append(c)
    team_clf = TeamClassifier(device=device)
    team_fit_ok = len(crops) >= 2
    if team_fit_ok:
        team_clf.fit(crops)

    # Pass 2: full frame-by-frame measurement
    tracker = sv.ByteTrack(minimum_consecutive_frames=3)
    ball_tracker = BallTracker(buffer_size=20)

    def ball_cb(img_slice: np.ndarray) -> sv.Detections:
        r = ball_model(img_slice, imgsz=640, verbose=False)[0]
        return sv.Detections.from_ultralytics(r)

    slicer = sv.InferenceSlicer(
        callback=ball_cb, overlap_filter=sv.OverlapFilter.NONE, slice_wh=(640, 640)
    )

    frames = 0
    frames_with_players = 0
    player_counts, gk_counts, ref_counts = [], [], []

    ball_eval_frames = 0
    frames_raw_ball = 0
    frames_tracked_ball = 0
    raw_ball_counts = []
    cur_ball_gap = 0
    max_ball_gap = 0

    track_frames = defaultdict(int)
    track_teams = defaultdict(list)

    kp_counts = []
    frames_kp_ge4 = 0
    frames_h_ok = 0
    frames_h_fail = 0
    reproj_errors = []
    total_proj = 0
    in_pitch_proj = 0
    out_pitch_proj = 0
    frames_all_in_pitch = 0
    frames_with_any_in_pitch = 0
    proj_step_jumps = []
    prev_track_pitch = {}

    for idx, frame in enumerate(sv.get_video_frames_generator(str(video))):
        frames += 1

        # Player detection + tracking
        res_p = player_model(frame, imgsz=1280, verbose=False)[0]
        det = sv.Detections.from_ultralytics(res_p)
        n_pl = int((det.class_id == PLAYER_CLASS_ID).sum())
        n_gk = int((det.class_id == GOALKEEPER_CLASS_ID).sum())
        n_ref = int((det.class_id == REFEREE_CLASS_ID).sum())
        player_counts.append(n_pl)
        gk_counts.append(n_gk)
        ref_counts.append(n_ref)
        if n_pl > 0:
            frames_with_players += 1

        tracked = tracker.update_with_detections(det)
        pl_tr = tracked[tracked.class_id == PLAYER_CLASS_ID]
        for tid in pl_tr.tracker_id:
            track_frames[int(tid)] += 1

        # Team classification consistency
        if team_fit_ok and len(pl_tr) > 0:
            pl_crops = [sv.crop_image(frame, xyxy) for xyxy in pl_tr.xyxy]
            valid = np.array([c.size != 0 for c in pl_crops], dtype=bool)
            if valid.any():
                preds = team_clf.predict([c for c in pl_crops if c.size != 0])
                for tid, team_id in zip(pl_tr.tracker_id[valid], preds):
                    track_teams[int(tid)].append(int(team_id))

        # Ball detection + tracker
        if idx % stride_ball == 0:
            ball_eval_frames += 1
            b_raw = slicer(frame).with_nms(threshold=0.1)
            raw_ball_counts.append(len(b_raw))
            if len(b_raw) > 0:
                frames_raw_ball += 1
            b_tr = ball_tracker.update(b_raw)
            if len(b_tr) > 0:
                frames_tracked_ball += 1
                cur_ball_gap = 0
            else:
                cur_ball_gap += 1
                max_ball_gap = max(max_ball_gap, cur_ball_gap)

        # Pitch keypoints + upstream ViewTransformer
        res_k = pitch_model(frame, verbose=False)[0]
        kps = sv.KeyPoints.from_ultralytics(res_k)
        if len(kps.xy) > 0 and kps.xy[0].shape[0] == len(pitch_vertices):
            pts = kps.xy[0]
            mask = (pts[:, 0] > 1) & (pts[:, 1] > 1)
            n_kp = int(mask.sum())
        else:
            pts = np.zeros((0, 2), dtype=np.float32)
            mask = np.zeros((0,), dtype=bool)
            n_kp = 0
        kp_counts.append(n_kp)

        if n_kp >= 4:
            frames_kp_ge4 += 1
            try:
                src = pts[mask].astype(np.float32)
                dst = pitch_vertices[mask].astype(np.float32)
                vt = ViewTransformer(source=src, target=dst)
                # Reprojection error (image -> pitch -> image)
                inv_ok, inv_m = cv2.invert(vt.m)
                if inv_ok:
                    reproj = cv2.perspectiveTransform(
                        dst.reshape(-1, 1, 2), inv_m
                    ).reshape(-1, 2)
                    err = np.linalg.norm(reproj - src, axis=1)
                    if np.isfinite(err).all():
                        reproj_errors.append(float(np.median(err)))
                # Project tracked players
                if len(pl_tr) > 0:
                    xy = pl_tr.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    txy = vt.transform_points(xy)
                    if np.isfinite(txy).all():
                        frames_h_ok += 1
                        in_b = (
                            (txy[:, 0] >= -PITCH_MARGIN_CM)
                            & (txy[:, 0] <= pitch_cfg.length + PITCH_MARGIN_CM)
                            & (txy[:, 1] >= -PITCH_MARGIN_CM)
                            & (txy[:, 1] <= pitch_cfg.width + PITCH_MARGIN_CM)
                        )
                        n_in = int(in_b.sum())
                        n_out = int((~in_b).sum())
                        total_proj += len(txy)
                        in_pitch_proj += n_in
                        out_pitch_proj += n_out
                        if n_out == 0:
                            frames_all_in_pitch += 1
                        if n_in > 0:
                            frames_with_any_in_pitch += 1
                        cur_pitch = {}
                        for tid, pxy, ok_in in zip(pl_tr.tracker_id, txy, in_b):
                            tid_i = int(tid)
                            if ok_in:
                                cur_pitch[tid_i] = pxy
                                if tid_i in prev_track_pitch:
                                    # step distance in meters (cm / 100)
                                    step_m = float(np.linalg.norm(pxy - prev_track_pitch[tid_i]) / 100.0)
                                    proj_step_jumps.append(step_m)
                        prev_track_pitch = cur_pitch
                    else:
                        frames_h_fail += 1
                        prev_track_pitch = {}
                else:
                    frames_h_ok += 1
                    prev_track_pitch = {}
            except Exception:
                frames_h_fail += 1
                prev_track_pitch = {}
        else:
            frames_h_fail += 1
            prev_track_pitch = {}

    # Track team flip rate
    flips, transitions = 0, 0
    for seq in track_teams.values():
        if len(seq) >= 2:
            transitions += len(seq) - 1
            flips += sum(1 for a, b in zip(seq, seq[1:]) if a != b)

    durations = list(track_frames.values())
    elapsed = time.perf_counter() - t0
    return dict(
        clip=video.parent.name,
        group=video.parent.parent.name,
        video=str(video.relative_to(ROOT)),
        device=device,
        frames=frames,
        elapsed_seconds=round(elapsed, 2),
        player_detection=dict(
            frames_with_players=frames_with_players,
            coverage_pct=round(100.0 * frames_with_players / max(frames, 1), 2),
            mean_players=round(float(np.mean(player_counts)), 2),
            min_players=int(np.min(player_counts)),
            max_players=int(np.max(player_counts)),
            mean_goalkeepers=round(float(np.mean(gk_counts)), 2),
            mean_referees=round(float(np.mean(ref_counts)), 2),
        ),
        ball_detection=dict(
            evaluated_frames=ball_eval_frames,
            stride=stride_ball,
            frames_with_raw_ball=frames_raw_ball,
            raw_coverage_pct=round(100.0 * frames_raw_ball / max(ball_eval_frames, 1), 2),
            frames_with_tracked_ball=frames_tracked_ball,
            tracked_coverage_pct=round(100.0 * frames_tracked_ball / max(ball_eval_frames, 1), 2),
            max_missing_gap_frames=max_ball_gap,
            mean_raw_detections=round(float(np.mean(raw_ball_counts)), 2),
        ),
        player_tracking=dict(
            unique_player_tracks=len(durations),
            mean_track_duration_frames=round(float(np.mean(durations)), 2) if durations else 0.0,
            median_track_duration_frames=round(float(np.median(durations)), 2) if durations else 0.0,
            tracks_under_10_frames=sum(1 for d in durations if d < 10),
        ),
        team_classification=dict(
            fit_crops=len(crops),
            team_transitions=transitions,
            team_flips=flips,
            track_team_flip_rate_pct=round(100.0 * flips / max(transitions, 1), 2),
        ),
        pitch_and_homography=dict(
            mean_valid_keypoints=round(float(np.mean(kp_counts)), 2),
            min_valid_keypoints=int(np.min(kp_counts)),
            max_valid_keypoints=int(np.max(kp_counts)),
            frames_ge_4_keypoints=frames_kp_ge4,
            ge_4_keypoints_pct=round(100.0 * frames_kp_ge4 / max(frames, 1), 2),
            frames_homography_ok=frames_h_ok,
            homography_ok_pct=round(100.0 * frames_h_ok / max(frames, 1), 2),
            frames_homography_fail=frames_h_fail,
            reproj_err_px_median=round(float(np.median(reproj_errors)), 2) if reproj_errors else None,
            reproj_err_px_p90=round(float(np.percentile(reproj_errors, 90)), 2) if reproj_errors else None,
            total_player_projections=total_proj,
            in_pitch_projections=in_pitch_proj,
            out_of_pitch_projections=out_pitch_proj,
            out_of_pitch_rate_pct=round(100.0 * out_pitch_proj / max(total_proj, 1), 2),
            frames_all_players_in_pitch=frames_all_in_pitch,
            frames_all_in_pitch_pct=round(100.0 * frames_all_in_pitch / max(frames, 1), 2),
            step_jump_m_median=round(float(np.median(proj_step_jumps)), 3) if proj_step_jumps else None,
            step_jump_m_p95=round(float(np.percentile(proj_step_jumps, 95)), 3) if proj_step_jumps else None,
            step_jumps_gt_2m_pct=round(
                100.0 * sum(1 for x in proj_step_jumps if x > 2.0) / max(len(proj_step_jumps), 1), 2
            ),
            pitch_assumption_note='Upstream SoccerPitchConfiguration default 120x70 m (not measured stadium size).',
        ),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', nargs='+', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--ball-stride', type=int, default=1, help='Evaluate ball slicer every N frames (1=dense)')
    parser.add_argument('--record', type=Path, default=ROOT / 'benchmarks/baseline_telemetry.json')
    args = parser.parse_args(argv)
    dev = detect_device(args.device)
    rows = {r['clip']: r for r in json.loads(args.record.read_text())} if args.record.exists() else {}
    for v in args.videos:
        res = evaluate_clip(v.resolve(), dev, stride_ball=args.ball_stride)
        rows[res['clip']] = res
        write_json(args.record, sorted(rows.values(), key=lambda r: r['clip']))
        print(json.dumps({
            'clip': res['clip'],
            'players_mean': res['player_detection']['mean_players'],
            'ball_cov_pct': res['ball_detection']['tracked_coverage_pct'],
            'unique_tracks': res['player_tracking']['unique_player_tracks'],
            'team_flip_pct': res['team_classification']['track_team_flip_rate_pct'],
            'kp_mean': res['pitch_and_homography']['mean_valid_keypoints'],
            'h_ok_pct': res['pitch_and_homography']['homography_ok_pct'],
            'out_pitch_pct': res['pitch_and_homography']['out_of_pitch_rate_pct'],
            'reproj_med_px': res['pitch_and_homography']['reproj_err_px_median'],
        }), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
