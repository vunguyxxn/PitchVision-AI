"""Unified single-pass structured CV pipeline with pluggable stages and safe calibration guard."""
import argparse
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable

import cv2
import numpy as np
import supervision as sv

from backend.cv.config import detect_device, validate_video
from backend.cv.pipeline.exporter import JsonlFrameExporter, peak_memory, write_run_summary
from backend.cv.pipeline.models import ModelBundle
from backend.cv.pipeline.telemetry import PipelineTelemetry
from backend.cv.calibration import CalibrationEngine
from backend.cv.calibration.validator import FIFA_PITCH_PARAMS, project
from backend.cv.team import FastTeamClassifier, TrackTeamVoter, crop_jersey_torso, resolve_goalkeeper_team
from backend.cv.ball import RobustBallTracker, crop_roi, roi_to_full_frame
from backend.cv.tracking import CMCAwarePlayerTracker, SceneCutDetector
from backend.cv.pipeline.schema import (
    BallRecord,
    CalibrationRecord,
    CalibrationStatus,
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    FIFA_PITCH_ASSUMPTION_NOTE,
    FIFA_PITCH_LENGTH_M,
    FIFA_PITCH_WIDTH_M,
    FrameRecord,
    PITCH_ASSUMPTION_NOTE,
    PITCH_MARGIN_M,
    PlayerRecord,
    PositionSource,
    SCHEMA_VERSION,
)

LOG = logging.getLogger(__name__)

BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3
ROLE_BY_CLASS_ID = {
    GOALKEEPER_CLASS_ID: "goalkeeper",
    PLAYER_CLASS_ID: "player",
    REFEREE_CLASS_ID: "referee",
}
TEAM_FIT_STRIDE = 60


@dataclass
class PipelineStages:
    """Pluggable stage callables so Phase 03/04 can swap upgrades without rewriting the loop."""

    detect_players: Callable[[np.ndarray], sv.Detections]
    track_players: Callable[[sv.Detections], sv.Detections]
    detect_pitch: Callable[[np.ndarray], np.ndarray]
    calibrate: Callable[[np.ndarray], tuple[CalibrationRecord, Any | None]]
    detect_players_batch: Callable[[list[np.ndarray]], list[sv.Detections]] | None = None
    fit_teams: Callable[[list[np.ndarray]], None] | None = None
    predict_teams: Callable[[list[np.ndarray]], np.ndarray] | None = None
    detect_ball: Callable[[np.ndarray, int], tuple[sv.Detections, bool]] | None = None
    engine: str = "baseline"
    calibrate_frame: Callable | None = None
    track_ball: Callable | None = None
    team_voter: TrackTeamVoter | None = None
    scene_cut_detector: SceneCutDetector | None = None
    track_players_frame: Callable[[int, sv.Detections, np.ndarray], sv.Detections] | None = None
    on_scene_cut: Callable[[], None] | None = None
    tracking_stats: Callable[[], dict[str, int]] | None = None
    pitch_length_m: float = DEFAULT_PITCH_LENGTH_M
    pitch_width_m: float = DEFAULT_PITCH_WIDTH_M
    pitch_assumption_note: str = PITCH_ASSUMPTION_NOTE
    calibrator: str = "yolo"
    calib_stride: int = 1
    counters: dict[str, int] = field(default_factory=dict)


def safe_upstream_calibrate(
    keypoints_xy: np.ndarray,
    pitch_vertices_cm: np.ndarray,
) -> tuple[CalibrationRecord, Any | None]:
    """Wrap upstream ViewTransformer with a <4-keypoint / solver / non-finite guard."""
    from sports.common.view import ViewTransformer

    if keypoints_xy.ndim != 2 or keypoints_xy.shape[0] != pitch_vertices_cm.shape[0]:
        return (
            CalibrationRecord(
                valid=False,
                status=CalibrationStatus.INSUFFICIENT_KEYPOINTS.value,
                num_keypoints=0,
            ),
            None,
        )

    mask = (keypoints_xy[:, 0] > 1.0) & (keypoints_xy[:, 1] > 1.0)
    n_kp = int(mask.sum())
    if n_kp < 4:
        return (
            CalibrationRecord(
                valid=False,
                status=CalibrationStatus.INSUFFICIENT_KEYPOINTS.value,
                num_keypoints=n_kp,
            ),
            None,
        )

    src = keypoints_xy[mask].astype(np.float32)
    dst = pitch_vertices_cm[mask].astype(np.float32)
    try:
        vt = ViewTransformer(source=src, target=dst)
    except Exception:
        return (
            CalibrationRecord(
                valid=False,
                status=CalibrationStatus.SOLVER_FAILED.value,
                num_keypoints=n_kp,
            ),
            None,
        )

    if vt.m is None or not np.isfinite(vt.m).all():
        return (
            CalibrationRecord(
                valid=False,
                status=CalibrationStatus.NON_FINITE.value,
                num_keypoints=n_kp,
            ),
            None,
        )

    reproj_median: float | None = None
    inv_ok, inv_m = cv2.invert(vt.m)
    if inv_ok and np.isfinite(inv_m).all():
        reproj = cv2.perspectiveTransform(dst.reshape(-1, 1, 2), inv_m).reshape(-1, 2)
        errs = np.linalg.norm(reproj - src, axis=1)
        if np.isfinite(errs).all():
            reproj_median = float(np.median(errs))

    return (
        CalibrationRecord(
            valid=True,
            status=CalibrationStatus.OK.value,
            num_keypoints=n_kp,
            reproj_err_px_median=reproj_median,
            homography=vt.m.tolist(),
        ),
        vt,
    )


def resolve_goalkeepers_team_id(
    players_xy: np.ndarray,
    players_team_id: np.ndarray,
    goalkeepers_xy: np.ndarray,
) -> list[int | None]:
    """Match upstream centroid proximity rule; return None when either team is absent."""
    if len(goalkeepers_xy) == 0:
        return []
    if not (np.any(players_team_id == 0) and np.any(players_team_id == 1)):
        return [None] * len(goalkeepers_xy)
    c0 = players_xy[players_team_id == 0].mean(axis=0)
    c1 = players_xy[players_team_id == 1].mean(axis=0)
    return [0 if np.linalg.norm(gk - c0) < np.linalg.norm(gk - c1) else 1 for gk in goalkeepers_xy]


def _project_point_meters(
    pixel_xy: np.ndarray,
    cal: CalibrationRecord,
    transformer: Any | None,
) -> tuple[list[float] | None, str]:
    """Project a single image [x, y] to meters with explicit OBSERVED/INVALID/MISSING state."""
    if not cal.valid or transformer is None:
        return None, PositionSource.MISSING.value
    if hasattr(transformer, "project_points_m"):
        positions, sources = transformer.project_points_m(pixel_xy.reshape(1, 2))
        return positions[0], sources[0]
    try:
        pt_cm = transformer.transform_points(pixel_xy.reshape(1, 2).astype(np.float32))[0]
    except Exception:
        return None, PositionSource.INVALID.value
    if not np.isfinite(pt_cm).all():
        return None, PositionSource.INVALID.value
    x_m, y_m = float(pt_cm[0] / 100.0), float(pt_cm[1] / 100.0)
    in_bounds = (
        -PITCH_MARGIN_M <= x_m <= DEFAULT_PITCH_LENGTH_M + PITCH_MARGIN_M
        and -PITCH_MARGIN_M <= y_m <= DEFAULT_PITCH_WIDTH_M + PITCH_MARGIN_M
    )
    if not in_bounds:
        return None, PositionSource.INVALID.value
    return [x_m, y_m], PositionSource.OBSERVED.value


def build_default_stages(
    bundle: ModelBundle,
    ball_stride: int = 10,
    enable_ball: bool = True,
    enable_team: bool = True,
    player_imgsz: int = 1280,
) -> PipelineStages:
    """Build default upstream-backed stages (no RANSAC/CMC/voting upgrades in TASK-P02-01)."""
    from sports.common.ball import BallTracker
    from sports.common.team import TeamClassifier
    from sports.configs.soccer import SoccerPitchConfiguration

    pitch_cfg = SoccerPitchConfiguration()
    pitch_vertices_cm = np.array(pitch_cfg.vertices, dtype=np.float32)

    tracker = sv.ByteTrack(minimum_consecutive_frames=3)

    def detect_players(frame: np.ndarray) -> sv.Detections:
        res = bundle.player_model(frame, imgsz=player_imgsz, half=bundle.half, verbose=False)[0]
        return sv.Detections.from_ultralytics(res)

    def detect_players_batch(frames: list[np.ndarray]) -> list[sv.Detections]:
        if not frames:
            return []
        results = bundle.player_model(frames, imgsz=player_imgsz, half=bundle.half, verbose=False)
        return [sv.Detections.from_ultralytics(res) for res in results]

    def track_players(det: sv.Detections) -> sv.Detections:
        return tracker.update_with_detections(det)

    def detect_pitch(frame: np.ndarray) -> np.ndarray:
        res = bundle.pitch_model(frame, half=bundle.half, verbose=False)[0]
        kps = sv.KeyPoints.from_ultralytics(res)
        if len(kps.xy) == 0:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(kps.xy[0], dtype=np.float32)

    def calibrate(kps_xy: np.ndarray) -> tuple[CalibrationRecord, Any | None]:
        return safe_upstream_calibrate(kps_xy, pitch_vertices_cm)

    fit_teams = None
    predict_teams = None
    if enable_team and bundle.team_model_path is not None:
        team_clf = TeamClassifier(device=bundle.device)
        fitted = {"ok": False}

        def _fit(crops: list[np.ndarray]) -> None:
            if len(crops) >= 2:
                team_clf.fit(crops)
                fitted["ok"] = True

        def _predict(crops: list[np.ndarray]) -> np.ndarray:
            if not fitted["ok"] or not crops:
                return np.array([], dtype=int)
            return np.asarray(team_clf.predict(crops), dtype=int)

        fit_teams, predict_teams = _fit, _predict

    detect_ball = None
    if enable_ball and bundle.ball_model is not None:
        ball_tracker = BallTracker(buffer_size=20)

        def _ball_cb(img_slice: np.ndarray) -> sv.Detections:
            res = bundle.ball_model(img_slice, imgsz=640, half=bundle.half, verbose=False)[0]
            return sv.Detections.from_ultralytics(res)

        slicer = sv.InferenceSlicer(
            callback=_ball_cb,
            overlap_filter=sv.OverlapFilter.NONE,
            slice_wh=(640, 640),
        )

        def _detect_ball(frame: np.ndarray, frame_idx: int) -> tuple[sv.Detections, bool]:
            if frame_idx % max(ball_stride, 1) != 0:
                return sv.Detections.empty(), False
            raw = slicer(frame).with_nms(threshold=0.1)
            return ball_tracker.update(raw), True

        detect_ball = _detect_ball

    return PipelineStages(
        detect_players=detect_players,
        detect_players_batch=detect_players_batch,
        track_players=track_players,
        detect_pitch=detect_pitch,
        calibrate=calibrate,
        fit_teams=fit_teams,
        predict_teams=predict_teams,
        detect_ball=detect_ball,
    )


class _CalibrationProjection:
    """Keep the engine's projection checks and source semantics in one place."""
    def __init__(self, engine, result):
        self.engine, self.result = engine, result

    def project_points_m(self, points):
        return self.engine.project_points_m(points, self.result)


def build_upgraded_stages(
    bundle: ModelBundle, ball_fullscan_stride: int = 1,
    enable_ball: bool = True, enable_team: bool = True,
    calibrator: str = "yolo", calib_stride: int = 1,
    player_imgsz: int = 1280, pnlcalib_engine: Any | None = None,
    team_lock_votes: int = 8,
    team_classifier: Any | None = None,
) -> PipelineStages:
    """Reuse baseline model/player stages; replace calibration, tracking, team, and ball adapters."""
    if ball_fullscan_stride < 1:
        raise ValueError("ball_fullscan_stride must be positive")
    if calib_stride < 1:
        raise ValueError("calib_stride must be positive")
    if player_imgsz < 320:
        raise ValueError("player_imgsz must be >= 320")
    if calibrator not in ("yolo", "pnlcalib"):
        raise ValueError(f"Unsupported calibrator: {calibrator}")
    from sports.configs.soccer import SoccerPitchConfiguration

    stages = build_default_stages(
        bundle, enable_ball=False, enable_team=False, player_imgsz=player_imgsz
    )
    if enable_team and bundle.team_model_path is not None:
        fast_team_clf = (
            team_classifier
            if team_classifier is not None
            else FastTeamClassifier(
                model_path=bundle.team_model_path,
                device=bundle.device,
                half=bundle.half,
                batch_size=32,
            )
        )
        fitted = {"ok": False}

        def _fit_fast(crops: list[np.ndarray]) -> None:
            if len(crops) >= 2:
                fast_team_clf.fit(crops)
                fitted["ok"] = True

        def _predict_fast(crops: list[np.ndarray]) -> np.ndarray:
            if not fitted["ok"] or not crops:
                return np.array([], dtype=int)
            return np.asarray(fast_team_clf.predict(crops), dtype=int)

        stages.fit_teams, stages.predict_teams = _fit_fast, _predict_fast
    stages.engine = "upgraded"
    stages.calibrator = calibrator
    stages.calib_stride = calib_stride
    stages.pitch_length_m = FIFA_PITCH_LENGTH_M
    stages.pitch_width_m = FIFA_PITCH_WIDTH_M
    stages.pitch_assumption_note = FIFA_PITCH_ASSUMPTION_NOTE
    stages.team_voter = (
        TrackTeamVoter(
            min_votes_for_label=1 if team_lock_votes <= 2 else 3,
            min_votes_to_lock=max(1, team_lock_votes),
        )
        if enable_team
        else None
    )
    stages.counters = {"ball_roi_frames": 0, "ball_fullscan_frames": 0,
                       "ball_fullscan_skipped_frames": 0, "ball_out_of_pitch_filtered": 0}
    vertices = np.asarray(SoccerPitchConfiguration(**FIFA_PITCH_PARAMS).vertices, dtype=np.float64)

    if calibrator == "pnlcalib":
        from backend.cv.calibration.pnlcalib_adapter import PNLCALIB_PITCH_NOTE, PnLCalibEngine

        stages.pitch_assumption_note = PNLCALIB_PITCH_NOTE
        if pnlcalib_engine is not None:
            calibration = pnlcalib_engine
            calibration.calib_stride = calib_stride
            calibration.reset()
        else:
            calibration = PnLCalibEngine(
                device=bundle.device, half=bundle.half, calib_stride=calib_stride
            )

        def detect_pitch(_frame):
            return np.empty((0, 2), dtype=np.float64), None

        def calibrate_frame(_xy, _confidence, frame):
            result = calibration.update(frame)
            record = CalibrationRecord(
                valid=result.valid, status=result.status, num_keypoints=result.num_keypoints,
                reproj_err_px_median=result.reproj_err_px_median,
                homography=None if result.homography is None else result.homography.tolist(),
                source=result.source, num_inliers=result.num_inliers, confidence=result.confidence)
            return record, _CalibrationProjection(calibration, result)
    else:
        calibration = CalibrationEngine()

        def detect_pitch(frame):
            res = bundle.pitch_model(frame, half=bundle.half, verbose=False)[0]
            kps = sv.KeyPoints.from_ultralytics(res)
            if len(kps.xy) == 0:
                return np.zeros_like(vertices), None
            xy = np.asarray(kps.xy[0], dtype=np.float64)
            if xy.shape != vertices.shape:
                raise ValueError(f"unexpected pitch landmark shape: {xy.shape}")
            confidence = None if kps.confidence is None else np.asarray(kps.confidence[0])
            return xy, confidence

        def calibrate_frame(xy, confidence, frame):
            result = calibration.update(xy, vertices, confidences=confidence, frame_bgr=frame)
            record = CalibrationRecord(
                valid=result.valid, status=result.status, num_keypoints=result.num_keypoints,
                reproj_err_px_median=result.reproj_err_px_median,
                homography=None if result.homography is None else result.homography.tolist(),
                source=result.source, num_inliers=result.num_inliers, confidence=result.confidence)
            return record, _CalibrationProjection(calibration, result)

    stages.detect_pitch = detect_pitch
    stages.calibrate_frame = calibrate_frame

    scene_cut = SceneCutDetector()
    cmc_tracker = CMCAwarePlayerTracker(minimum_consecutive_frames=3, max_stitch_frames=10)
    stages.scene_cut_detector = scene_cut
    stages.track_players_frame = lambda frame_id, dets, frame: cmc_tracker.update(
        frame_id, dets, frame_bgr=frame
    )
    stages.tracking_stats = cmc_tracker.get_stats

    ball_tracker_obj = None
    if enable_ball and bundle.ball_model is not None:
        ball_tracker_obj = RobustBallTracker()
        tracker = ball_tracker_obj

        def detect_one(image):
            result = bundle.ball_model(image, imgsz=640, half=bundle.half, verbose=False)[0]
            return sv.Detections.from_ultralytics(result)

        def detect_fullscan_batched(frame: np.ndarray) -> sv.Detections:
            height, width = frame.shape[:2]
            slice_w, slice_h = 640, 640
            step_x = max(1, int(slice_w * 0.8))
            step_y = max(1, int(slice_h * 0.8))
            xs = list(range(0, max(1, width - slice_w + 1), step_x))
            if not xs or xs[-1] + slice_w < width:
                xs.append(max(0, width - slice_w))
            ys = list(range(0, max(1, height - slice_h + 1), step_y))
            if not ys or ys[-1] + slice_h < height:
                ys.append(max(0, height - slice_h))

            tiles: list[np.ndarray] = []
            offsets: list[tuple[int, int]] = []
            for y0 in ys:
                y1 = min(height, y0 + slice_h)
                for x0 in xs:
                    x1 = min(width, x0 + slice_w)
                    tiles.append(frame[y0:y1, x0:x1])
                    offsets.append((x0, y0))

            results = bundle.ball_model(tiles, imgsz=640, half=bundle.half, verbose=False)
            all_xyxy: list[np.ndarray] = []
            all_conf: list[np.ndarray] = []
            all_cid: list[np.ndarray] = []
            for res, (ox, oy) in zip(results, offsets):
                d = sv.Detections.from_ultralytics(res)
                if len(d) == 0:
                    continue
                shifted = d.xyxy.copy()
                shifted[:, [0, 2]] += ox
                shifted[:, [1, 3]] += oy
                all_xyxy.append(shifted)
                if d.confidence is not None:
                    all_conf.append(d.confidence)
                if d.class_id is not None:
                    all_cid.append(d.class_id)
            if not all_xyxy:
                return sv.Detections.empty()
            merged = sv.Detections(
                xyxy=np.concatenate(all_xyxy, axis=0),
                confidence=np.concatenate(all_conf, axis=0) if all_conf else None,
                class_id=np.concatenate(all_cid, axis=0) if all_cid else None,
            )
            return merged.with_nms(threshold=0.1)

        def track_ball(frame, frame_id, cal_rec=None):
            height, width = frame.shape[:2]
            roi = tracker.suggest_roi((width, height))
            evaluated = True
            if roi is not None:
                stages.counters["ball_roi_frames"] += 1
                raw = detect_one(crop_roi(frame, roi))
                boxes = roi_to_full_frame(raw.xyxy, roi)
            elif frame_id % ball_fullscan_stride == 0:
                stages.counters["ball_fullscan_frames"] += 1
                raw = detect_fullscan_batched(frame)
                boxes = raw.xyxy
            else:
                stages.counters["ball_fullscan_skipped_frames"] += 1
                evaluated = False
                raw, boxes = sv.Detections.empty(), np.empty((0, 4))
            confs = raw.confidence
            # Filter out crowd/stand/scoreboard false positives projecting outside pitch (+-3 m margin)
            if (
                len(boxes) > 0
                and cal_rec is not None
                and cal_rec.valid
                and cal_rec.homography is not None
            ):
                b_arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
                bottom_centers = np.column_stack(((b_arr[:, 0] + b_arr[:, 2]) * 0.5, b_arr[:, 3]))
                proj_m = project(np.asarray(cal_rec.homography, dtype=np.float64), bottom_centers) / 100.0
                margin = 3.0
                in_pitch = (
                    np.isfinite(proj_m).all(axis=1)
                    & (proj_m[:, 0] >= -margin)
                    & (proj_m[:, 0] <= FIFA_PITCH_LENGTH_M + margin)
                    & (proj_m[:, 1] >= -margin)
                    & (proj_m[:, 1] <= FIFA_PITCH_WIDTH_M + margin)
                )
                stages.counters["ball_out_of_pitch_filtered"] += int((~in_pitch).sum())
                boxes = b_arr[in_pitch]
                if confs is not None:
                    confs = np.asarray(confs)[in_pitch]
            return tracker.update(frame_id, boxes, confs), evaluated

        stages.track_ball = track_ball

    def on_scene_cut() -> None:
        calibration.reset()
        cmc_tracker.reset()
        if stages.team_voter is not None:
            stages.team_voter.reset()
        if ball_tracker_obj is not None:
            ball_tracker_obj.reset()

    stages.on_scene_cut = on_scene_cut
    return stages


def _render_frame(frame: np.ndarray, record: FrameRecord) -> np.ndarray:
    out = frame.copy()
    colors = {0: (255, 191, 0), 1: (147, 20, 255), None: (0, 215, 255)}
    for p in record.players:
        x1, y1, x2, y2 = [int(round(v)) for v in p.bbox_xyxy]
        color = colors.get(p.team_id, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tag = f"{p.role[:2]}#{p.track_id}" if p.track_id is not None else p.role[:2]
        cv2.putText(out, tag, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    if record.ball and record.ball.detected and record.ball.pixel_position:
        bx, by = [int(round(v)) for v in record.ball.pixel_position]
        cv2.circle(out, (bx, by), 7, (0, 255, 255), 2)
    badge = f"f{record.frame_id} cal:{record.calibration.status} ({record.calibration.num_keypoints}kp)"
    cv2.putText(out, badge, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if record.calibration.valid else (0, 0, 255), 2)
    return out


def _iter_video_frames(video_path: Path, frame_stride: int = 1, max_frames: int | None = None):
    """Yield (true_frame_id, bgr_frame) using cap.grab() to skip intermediate decodes fast."""
    if frame_stride == 1:
        for frame_id, frame in enumerate(sv.get_video_frames_generator(str(video_path))):
            if max_frames is not None and frame_id >= max_frames:
                break
            yield frame_id, frame
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frame_id = 0
    try:
        while True:
            if max_frames is not None and frame_id >= max_frames:
                break
            if not cap.grab():
                break
            if frame_id % frame_stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield frame_id, frame
            frame_id += 1
    finally:
        cap.release()


def _sample_keyframes(video_path: Path, total_frames: int, n_keyframes: int = 14) -> list[np.ndarray]:
    """Sample evenly spaced BGR keyframes in a single forward grab() pass for fast Pass-1 fitting."""
    if total_frames <= 0 or n_keyframes <= 0:
        return []
    count = min(n_keyframes, total_frames)
    targets = set(np.linspace(0, max(0, total_frames - 1), count, dtype=int).tolist())
    max_idx = max(targets)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    frames: list[np.ndarray] = []
    frame_id = 0
    try:
        while frame_id <= max_idx:
            if not cap.grab():
                break
            if frame_id in targets:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    frames.append(frame)
            frame_id += 1
    finally:
        cap.release()
    return frames


def _iter_frame_batches(frame_iter, batch_size: int):
    batch: list[tuple[int, np.ndarray]] = []
    for item in frame_iter:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


class UnifiedCVPipeline:
    """Single-pass structured CV pipeline exporting frames.jsonl and run_summary.json."""

    def __init__(
        self,
        stages: PipelineStages,
        device: str = "cpu",
        half: bool = False,
        ball_stride: int = 10,
        enable_ball: bool = True,
        enable_team: bool = True,
        frame_stride: int = 1,
        player_batch_size: int = 1,
    ) -> None:
        if frame_stride < 1:
            raise ValueError("frame_stride must be positive")
        if player_batch_size < 1:
            raise ValueError("player_batch_size must be positive")
        self.stages = stages
        self.device = device
        self.half = half
        self.ball_stride = ball_stride
        self.enable_ball = enable_ball
        self.enable_team = enable_team
        self.frame_stride = frame_stride
        self.player_batch_size = player_batch_size
        self.engine = stages.engine

    def _voted_teams(self, frame, frame_id, tracked, cal_rec, transformer, counts):
        voter = self.stages.team_voter
        anchors = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        indices, tids = [], []
        if tracked.tracker_id is not None:
            for i, (cid, tid) in enumerate(zip(tracked.class_id, tracked.tracker_id)):
                if cid == PLAYER_CLASS_ID and tid is not None:
                    indices.append(i)
                    tids.append(int(tid))
        raw = [None] * len(tids)
        pending, crops = [], []
        for row, (i, tid) in enumerate(zip(indices, tids)):
            if not voter.needs_classification(tid, frame_id):
                counts["siglip_queries_skipped"] += 1
                continue
            crop = crop_jersey_torso(frame, tracked.xyxy[i])
            if crop is not None:
                pending.append(row)
                crops.append(crop)
            else:
                counts["siglip_crops_rejected"] += 1
        if crops:
            predictions = self.stages.predict_teams(crops)
            if len(predictions) not in (0, len(crops)):
                raise ValueError("team classifier output/crop length mismatch")
            counts["siglip_queries_executed"] += len(predictions)
            for row, prediction in zip(pending, predictions):
                raw[row] = prediction
        teams = voter.update_frame(frame_id, tids, raw)
        assignments = {i: teams[tid] for i, tid in zip(indices, tids)}
        # Only known outfield assignments can contribute to keeper centroids.
        known = {team: [i for i in indices if assignments.get(i) == team] for team in (0, 1)}
        pitch = {i: _project_point_meters(anchors[i], cal_rec, transformer)[0]
                 for i in range(len(tracked))} if cal_rec.valid else {}
        for i, cid in enumerate(tracked.class_id):
            if cid != GOALKEEPER_CLASS_ID:
                continue
            pitch_teams = {team: [pitch[j] for j in known[team] if pitch.get(j) is not None]
                           for team in (0, 1)}
            if pitch.get(i) is not None and all(pitch_teams.values()):
                assignments[i] = resolve_goalkeeper_team(pitch[i], pitch_teams[0], pitch_teams[1])
            else:
                assignments[i] = resolve_goalkeeper_team(anchors[i], anchors[known[0]], anchors[known[1]])
        return assignments

    def run(
        self,
        video_path: Path,
        output_dir: Path,
        max_frames: int | None = None,
        render_video: bool = False,
        cancel_event: Any | None = None,
        progress_cb: Callable[[int, int | None], None] | None = None,
    ) -> dict[str, Any]:
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        meta = validate_video(video_path)
        fps = float(meta["fps"])
        total_target = min(int(meta["frames"]), max_frames) if max_frames is not None else int(meta["frames"])
        expected_processed = (total_target + self.frame_stride - 1) // self.frame_stride if total_target > 0 else 0

        if self.device == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()

        # Pass 1: fit unsupervised team classifier when enabled
        t_pass1 = time.perf_counter()
        fit_crops_count = 0
        if self.enable_team and self.stages.fit_teams is not None:
            crops: list[np.ndarray] = []
            if self.engine == "upgraded":
                keyframes = _sample_keyframes(video_path, total_target, n_keyframes=14)
                batch_sz = max(1, self.player_batch_size)
                detections: list[sv.Detections] = []
                if self.stages.detect_players_batch is not None:
                    for start in range(0, len(keyframes), batch_sz):
                        detections.extend(
                            self.stages.detect_players_batch(keyframes[start : start + batch_sz])
                        )
                else:
                    detections = [self.stages.detect_players(f) for f in keyframes]
                for frame, det in zip(keyframes, detections):
                    pl = det[det.class_id == PLAYER_CLASS_ID]
                    for xyxy in pl.xyxy:
                        crop = crop_jersey_torso(frame, xyxy)
                        if crop is not None and crop.size != 0:
                            crops.append(crop)
            else:
                for _fid, frame in _iter_video_frames(video_path, TEAM_FIT_STRIDE, max_frames):
                    det = self.stages.detect_players(frame)
                    pl = det[det.class_id == PLAYER_CLASS_ID]
                    for xyxy in pl.xyxy:
                        crop = sv.crop_image(frame, xyxy)
                        if crop is not None and crop.size != 0:
                            crops.append(crop)
            fit_crops_count = len(crops)
            self.stages.fit_teams(crops)
        pass1_s = time.perf_counter() - t_pass1
        LOG.info("Pass 1 (%s) finished: %d crops in %.2fs", self.engine, fit_crops_count, pass1_s)

        # Pass 2: single streaming frame-by-frame pass
        writer = None
        annotated_path = None
        if render_video:
            output_dir.mkdir(parents=True, exist_ok=True)
            annotated_path = output_dir / "annotated.mp4"
            writer = cv2.VideoWriter(
                str(annotated_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (int(meta["width"]), int(meta["height"])),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Video encoder failed: {annotated_path}")

        frames_processed = 0
        cal_ok = 0
        cal_fail = 0
        total_player_records = 0
        observed_pos = 0
        invalid_pos = 0
        missing_pos = 0
        ball_eval_frames = 0
        ball_detected_frames = 0
        unique_tracks: set[int] = set()
        telemetry = PipelineTelemetry()
        query_counts = {"siglip_queries_executed": 0, "siglip_queries_skipped": 0,
                        "siglip_crops_rejected": 0}
        estimated_pos = 0
        scene_cuts_detected = 0

        try:
            with JsonlFrameExporter(output_dir) as exporter:
                for batch in _iter_frame_batches(
                    _iter_video_frames(video_path, self.frame_stride, max_frames),
                    self.player_batch_size,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Pipeline cancelled")
                    if self.player_batch_size > 1 and self.stages.detect_players_batch is not None:
                        batch_dets = self.stages.detect_players_batch([f for _, f in batch])
                    else:
                        batch_dets = [self.stages.detect_players(f) for _, f in batch]

                    for (frame_id, frame), raw_det in zip(batch, batch_dets):
                        if cancel_event is not None and cancel_event.is_set():
                            raise RuntimeError("Pipeline cancelled")

                        # 0. Hard scene-cut detection -> synchronized reset across all temporal stages
                        if self.stages.scene_cut_detector is not None:
                            cut = self.stages.scene_cut_detector.update(frame)
                            if cut.is_cut:
                                scene_cuts_detected += 1
                                if self.stages.on_scene_cut is not None:
                                    self.stages.on_scene_cut()

                        # 1. Pitch keypoints + safe calibration
                        pitch_observation = self.stages.detect_pitch(frame)
                        if isinstance(pitch_observation, tuple):
                            kps_xy, kp_conf = pitch_observation
                        else:
                            kps_xy, kp_conf = pitch_observation, None
                        if self.stages.calibrate_frame is not None:
                            cal_rec, transformer = self.stages.calibrate_frame(kps_xy, kp_conf, frame)
                        else:
                            cal_rec, transformer = self.stages.calibrate(kps_xy)
                        if cal_rec.valid:
                            cal_ok += 1
                        else:
                            cal_fail += 1

                        # 2. Player/GK/Ref detection + tracking (exclude player-model noisy ball class)
                        non_ball_mask = np.isin(
                            raw_det.class_id, [GOALKEEPER_CLASS_ID, PLAYER_CLASS_ID, REFEREE_CLASS_ID]
                        ) if len(raw_det) > 0 else np.zeros((0,), dtype=bool)
                        if self.stages.track_players_frame is not None:
                            tracked = self.stages.track_players_frame(frame_id, raw_det[non_ball_mask], frame)
                        else:
                            tracked = self.stages.track_players(raw_det[non_ball_mask])

                        # 3. Team classification on tracked players + goalkeeper centroid resolution
                        player_indices = [
                            i for i, cid in enumerate(tracked.class_id) if int(cid) == PLAYER_CLASS_ID
                        ] if len(tracked) > 0 else []
                        gk_indices = [
                            i for i, cid in enumerate(tracked.class_id) if int(cid) == GOALKEEPER_CLASS_ID
                        ] if len(tracked) > 0 else []

                        team_by_idx: dict[int, int | None] = {}
                        if (self.enable_team and self.stages.predict_teams is not None and
                                self.stages.team_voter is not None):
                            team_by_idx = self._voted_teams(frame, frame_id, tracked, cal_rec,
                                                            transformer, query_counts)
                        elif self.enable_team and self.stages.predict_teams is not None and player_indices:
                            valid_p_indices = []
                            valid_crops = []
                            for i in player_indices:
                                c = sv.crop_image(frame, tracked.xyxy[i])
                                if c.size != 0:
                                    valid_p_indices.append(i)
                                    valid_crops.append(c)
                            if valid_crops:
                                preds = self.stages.predict_teams(valid_crops)
                                query_counts["siglip_queries_executed"] += len(preds)
                                for i, tid in zip(valid_p_indices, preds):
                                    team_by_idx[i] = int(tid)
                                if gk_indices and len(preds) == len(valid_p_indices):
                                    anchors = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                                    p_xy = anchors[valid_p_indices]
                                    g_xy = anchors[gk_indices]
                                    gk_teams = resolve_goalkeepers_team_id(p_xy, preds, g_xy)
                                    for i, gtid in zip(gk_indices, gk_teams):
                                        team_by_idx[i] = gtid

                        # 4. Build PlayerRecords with strict calibration/position invariants
                        player_records: list[PlayerRecord] = []
                        if len(tracked) > 0:
                            anchors = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                            confs = tracked.confidence if tracked.confidence is not None else [None] * len(tracked)
                            tids = tracked.tracker_id if tracked.tracker_id is not None else [None] * len(tracked)
                            for i in range(len(tracked)):
                                cid = int(tracked.class_id[i])
                                role = ROLE_BY_CLASS_ID.get(cid, "player")
                                tid = None if tids[i] is None else int(tids[i])
                                if tid is not None:
                                    unique_tracks.add(tid)
                                conf = None if confs[i] is None else float(confs[i])
                                pix = anchors[i]
                                pitch_xy, pos_src = _project_point_meters(pix, cal_rec, transformer)
                                if pos_src == PositionSource.OBSERVED.value:
                                    observed_pos += 1
                                elif pos_src == PositionSource.INVALID.value:
                                    invalid_pos += 1
                                elif pos_src == PositionSource.ESTIMATED.value:
                                    estimated_pos += 1
                                else:
                                    missing_pos += 1
                                player_records.append(
                                    PlayerRecord(
                                        track_id=tid,
                                        class_id=cid,
                                        role=role,
                                        team_id=team_by_idx.get(i),
                                        bbox_xyxy=[float(v) for v in tracked.xyxy[i]],
                                        pixel_position=[float(pix[0]), float(pix[1])],
                                        pitch_position=pitch_xy,
                                        detection_confidence=conf,
                                        calibration_valid=cal_rec.valid,
                                        position_source=pos_src,
                                        position_confidence=(cal_rec.confidence if self.engine == "upgraded"
                                                             and pitch_xy is not None else
                                                             conf if pos_src == "OBSERVED" else None),
                                    )
                                )
                            total_player_records += len(player_records)

                        # 5. Optional / strided Ball detection
                        ball_record: BallRecord | None = None
                        if self.enable_ball and self.stages.track_ball is not None:
                            try:
                                ball_state, evaluated = self.stages.track_ball(frame, frame_id, cal_rec)
                            except TypeError:
                                ball_state, evaluated = self.stages.track_ball(frame, frame_id)
                            ball_eval_frames += int(evaluated)
                            ball_detected_frames += int(ball_state.detected)
                            b_pitch, b_src = None, "MISSING"
                            if ball_state.pixel_position is not None:
                                b_pitch, b_src = _project_point_meters(
                                    np.asarray(ball_state.pixel_position), cal_rec, transformer)
                                if b_pitch is not None and ball_state.source == "ESTIMATED":
                                    b_src = "ESTIMATED"
                            ball_record = BallRecord(
                                detected=ball_state.detected,
                                bbox_xyxy=None if ball_state.bbox_xyxy is None else list(ball_state.bbox_xyxy),
                                pixel_position=None if ball_state.pixel_position is None else list(ball_state.pixel_position),
                                pitch_position=b_pitch, detection_confidence=ball_state.confidence,
                                position_source=b_src, tracking_source=ball_state.source,
                                missed_frames=ball_state.missed_frames)
                        elif self.enable_ball and self.stages.detect_ball is not None:
                            b_det, evaluated = self.stages.detect_ball(frame, frame_id)
                            if evaluated:
                                ball_eval_frames += 1
                                if len(b_det) > 0:
                                    ball_detected_frames += 1
                                    b_xyxy = b_det.xyxy[0]
                                    b_pix = b_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)[0]
                                    b_conf = None if b_det.confidence is None else float(b_det.confidence[0])
                                    b_pitch, b_src = _project_point_meters(b_pix, cal_rec, transformer)
                                    ball_record = BallRecord(
                                        detected=True,
                                        bbox_xyxy=[float(v) for v in b_xyxy],
                                        pixel_position=[float(b_pix[0]), float(b_pix[1])],
                                        pitch_position=b_pitch,
                                        detection_confidence=b_conf,
                                        position_source=b_src,
                                    )
                                else:
                                    ball_record = BallRecord(detected=False)

                        rec = FrameRecord(
                            frame_id=frame_id,
                            timestamp_s=frame_id / fps,
                            calibration=cal_rec,
                            players=player_records,
                            ball=ball_record,
                            keypoints_xy=[[float(pt[0]), float(pt[1])] for pt in kps_xy] if kps_xy.size else [],
                        )
                        exporter.write(rec)
                        telemetry.observe(rec)
                        if writer is not None:
                            writer.write(_render_frame(frame, rec))
                        frames_processed += 1
                        if progress_cb is not None and (frames_processed % 10 == 0 or frames_processed == expected_processed):
                            progress_cb(frames_processed, expected_processed)
        finally:
            if writer is not None:
                writer.release()

        elapsed = time.perf_counter() - t0
        mem = peak_memory(self.device)
        summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "engine": self.engine,
            "calibrator": self.stages.calibrator,
            "calib_stride": self.stages.calib_stride,
            "input": str(video_path),
            "video_meta": meta,
            "device": self.device,
            "half": self.half,
            "config": {
                "ball_stride": self.ball_stride,
                "enable_ball": self.enable_ball,
                "enable_team": self.enable_team,
                "frame_stride": self.frame_stride,
                "max_frames": max_frames,
                "render_video": render_video,
            },
            "frames_expected": expected_processed,
            "frames_processed": frames_processed,
            "elapsed_seconds": round(elapsed, 3),
            "processing_fps": round(frames_processed / elapsed, 3) if elapsed > 0 else 0.0,
            "peak_ram_bytes": mem["peak_ram_bytes"],
            "peak_vram_bytes": mem["peak_vram_bytes"],
            "team_fit_crops": fit_crops_count,
            "calibration_ok_frames": cal_ok,
            "calibration_fail_frames": cal_fail,
            "total_player_records": total_player_records,
            "observed_positions": observed_pos,
            "invalid_positions": invalid_pos,
            "missing_positions": missing_pos,
            "estimated_positions": estimated_pos,
            "ball_evaluated_frames": ball_eval_frames,
            "ball_detected_frames": ball_detected_frames,
            "unique_tracks": len(unique_tracks),
            "pitch_length_m": self.stages.pitch_length_m,
            "pitch_width_m": self.stages.pitch_width_m,
            "pitch_assumption_note": self.stages.pitch_assumption_note,
            "outputs": {
                "frames_jsonl": str(output_dir / "frames.jsonl"),
                "annotated_video": None if annotated_path is None else str(annotated_path),
            },
        }
        summary.update(telemetry.summary())
        summary.update(query_counts)
        summary.update(self.stages.counters)
        summary["scene_cuts_detected"] = scene_cuts_detected
        if self.stages.tracking_stats is not None:
            summary.update(self.stages.tracking_stats())
        for key in ("ball_roi_frames", "ball_fullscan_frames", "ball_fullscan_skipped_frames"):
            summary.setdefault(key, 0)
        queries = summary["siglip_queries_executed"] + summary["siglip_queries_skipped"]
        summary["siglip_skip_pct"] = 100 * summary["siglip_queries_skipped"] / queries if queries else None
        write_run_summary(output_dir, summary)
        return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--half", action="store_true", help="Enable FP16 inference on CUDA")
    parser.add_argument("--engine", choices=["baseline", "upgraded"], default="upgraded")
    parser.add_argument("--calibrator", choices=["yolo", "pnlcalib"], default="yolo",
                        help="Pitch calibrator backend for upgraded engine")
    parser.add_argument("--calib-stride", type=int, default=1,
                        help="Run PnLCalib every N frames (intervening frames bridged via LK flow)")
    parser.add_argument("--frame-stride", type=int, default=1,
                        help="Process every N-th video frame using cap.grab() while preserving true frame_id & timestamp_s")
    parser.add_argument("--player-imgsz", type=int, default=1280,
                        help="YOLO player detector input size (e.g., 768 for batched GPU, 1280 for full detail)")
    parser.add_argument("--player-batch-size", type=int, default=1,
                        help="Mini-batch size for YOLO player detection")
    parser.add_argument("--ball-fullscan-stride", type=int, default=1,
                        help="Upgraded lost-ball full-frame scan interval; ROI runs every frame")
    parser.add_argument("--ball-stride", type=int, default=10, help="Run ball slicer every N frames")
    parser.add_argument("--no-ball", action="store_true", help="Disable ball detection stage")
    parser.add_argument("--no-team", action="store_true", help="Disable team classification stage")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit processed frames")
    parser.add_argument("--render-video", action="store_true", help="Write annotated.mp4 overlay")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = detect_device(args.device)
    need_yolo_pitch = (args.engine == "baseline") or (args.calibrator == "yolo")
    bundle = ModelBundle.load(
        device=device,
        half=args.half,
        enable_ball=not args.no_ball,
        enable_team=not args.no_team,
        enable_pitch=need_yolo_pitch,
    )
    if args.ball_fullscan_stride < 1:
        parser.error("--ball-fullscan-stride must be positive")
    if args.calib_stride < 1:
        parser.error("--calib-stride must be positive")
    if args.frame_stride < 1:
        parser.error("--frame-stride must be positive")
    if args.player_imgsz < 320:
        parser.error("--player-imgsz must be >= 320")
    if args.player_batch_size < 1:
        parser.error("--player-batch-size must be positive")
    if args.engine == "baseline":
        stages = build_default_stages(
            bundle, args.ball_stride, not args.no_ball, not args.no_team, player_imgsz=args.player_imgsz
        )
    else:
        stages = build_upgraded_stages(
            bundle, args.ball_fullscan_stride, not args.no_ball, not args.no_team,
            calibrator=args.calibrator, calib_stride=args.calib_stride,
            player_imgsz=args.player_imgsz,
        )
    pipeline = UnifiedCVPipeline(
        stages=stages,
        device=bundle.device,
        half=bundle.half,
        ball_stride=args.ball_stride,
        enable_ball=not args.no_ball,
        enable_team=not args.no_team,
        frame_stride=args.frame_stride,
        player_batch_size=args.player_batch_size,
    )
    summary = pipeline.run(
        video_path=args.input,
        output_dir=args.output,
        max_frames=args.max_frames,
        render_video=args.render_video,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
