"""100% CPU ground-truth evaluator against SoccerNet SN-GSR-2024 Labels-GameState.json.

Evaluates exported UnifiedCVPipeline frames.jsonl without any GPU inference:
- Detection (all people & outfield players @ IoU >= 0.5)
- Tracking (IDF1, ID precision/recall, ID switches, fragmentation)
- Team classification (optimal clip-level binary permutation accuracy & unknown rate)
- Ball detection/tracking (OBSERVED-only vs OBSERVED+ESTIMATED @ center dist <= 25 px)
- Pitch coordinates in true meters (normalized 105x68 m, raw-centered 120x70 m,
  OBSERVED vs LK-flow ESTIMATED, and data_engine cleaned trajectories)
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.data_engine import TrackSample, TrackSeries, clean_track_trajectory

GT_PLAYER_CAT = 1
GT_GK_CAT = 2
GT_REF_CAT = 3
GT_BALL_CAT = 4
GT_PEOPLE_CATS = {GT_PLAYER_CAT, GT_GK_CAT, GT_REF_CAT}
PRED_PLAYER_CLASS = 2


def roboflow_to_soccernet_normalized(
    x_rf_m: float,
    y_rf_m: float,
    pitch_length_m: float = 120.0,
    pitch_width_m: float = 70.0,
) -> tuple[float, float]:
    """Map [0..L] x [0..W] pitch meters (top-left origin) to SoccerNet 105x68 m (center origin)."""
    return (x_rf_m / pitch_length_m - 0.5) * 105.0, (y_rf_m / pitch_width_m - 0.5) * 68.0


def roboflow_to_soccernet_raw_centered(
    x_rf_m: float,
    y_rf_m: float,
    pitch_length_m: float = 120.0,
    pitch_width_m: float = 70.0,
) -> tuple[float, float]:
    """Center [0..L] x [0..W] pitch meters at (0, 0) without rescaling pitch dimensions."""
    return x_rf_m - pitch_length_m * 0.5, y_rf_m - pitch_width_m * 0.5


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]  # (M, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]  # (1, N, 4)
    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    denom = area_a + area_b - inter
    return np.where(denom > 0.0, inter / denom, 0.0)


def match_boxes_iou(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 Hungarian matching maximizing total IoU subject to IoU >= threshold."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou = _iou_matrix(gt_boxes, pred_boxes)
    # Disallow pairs below threshold via large cost penalty
    cost = np.where(iou >= iou_threshold, -iou, 1e6)
    row_ind, col_ind = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        val = float(iou[r, c])
        if val >= iou_threshold:
            matches.append((int(r), int(c), val))
    return matches


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else None
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else None
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": None if prec is None else round(prec, 4),
        "recall": None if rec is None else round(rec, 4),
        "f1": None if f1 is None else round(f1, 4),
    }


def _coord_stats(dx_list: list[float], dy_list: list[float]) -> dict[str, Any]:
    if not dx_list:
        return {
            "count": 0,
            "mae_m": None,
            "rmse_m": None,
            "median_err_m": None,
            "p90_err_m": None,
            "mean_dx_m": None,
            "mean_dy_m": None,
        }
    dx = np.asarray(dx_list, dtype=np.float64)
    dy = np.asarray(dy_list, dtype=np.float64)
    dist = np.hypot(dx, dy)
    return {
        "count": int(len(dist)),
        "mae_m": round(float(np.mean(dist)), 3),
        "rmse_m": round(float(np.sqrt(np.mean(dist * dist))), 3),
        "median_err_m": round(float(np.median(dist)), 3),
        "p90_err_m": round(float(np.percentile(dist, 90)), 3),
        "mean_dx_m": round(float(np.mean(dx)), 3),
        "mean_dy_m": round(float(np.mean(dy)), 3),
    }


def _load_gsr_gt(labels_path: Path) -> tuple[set[int], dict[int, list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    image_id_to_frame: dict[str, int] = {}
    labeled_frames: set[int] = set()
    for img in data.get("images", []):
        fid = int(Path(img["file_name"]).stem) - 1
        image_id_to_frame[str(img["image_id"])] = fid
        if img.get("is_labeled") and img.get("has_labeled_person"):
            labeled_frames.add(fid)

    gt_people: dict[int, list[dict[str, Any]]] = defaultdict(list)
    gt_balls: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data.get("annotations", []):
        if ann.get("supercategory") != "object":
            continue
        fid = image_id_to_frame.get(str(ann.get("image_id")))
        if fid is None or fid not in labeled_frames:
            continue
        cat = int(ann.get("category_id", -1))
        b_img = ann.get("bbox_image")
        if not b_img or b_img.get("w", 0) <= 0 or b_img.get("h", 0) <= 0:
            continue
        x, y, w, h = float(b_img["x"]), float(b_img["y"]), float(b_img["w"]), float(b_img["h"])
        xyxy = [x, y, x + w, y + h]
        cx = float(b_img.get("x_center", x + w / 2.0))
        cy = float(b_img.get("y_center", y + h / 2.0))
        b_pitch = ann.get("bbox_pitch")
        pitch_xy = None
        if isinstance(b_pitch, dict):
            px, py = b_pitch.get("x_bottom_middle"), b_pitch.get("y_bottom_middle")
            if px is not None and py is not None and np.isfinite(px) and np.isfinite(py):
                pitch_xy = (float(px), float(py))
        attrs = ann.get("attributes") or {}
        item = {
            "track_id": ann.get("track_id"),
            "category_id": cat,
            "xyxy": xyxy,
            "center_xy": (cx, cy),
            "pitch_xy": pitch_xy,
            "team": attrs.get("team"),
            "role": attrs.get("role"),
        }
        if cat in GT_PEOPLE_CATS:
            gt_people[fid].append(item)
        elif cat == GT_BALL_CAT:
            gt_balls[fid].append(item)

    return labeled_frames, gt_people, gt_balls


def _build_cleaned_lookup(frames_jsonl: Path) -> dict[tuple[int, int], tuple[float, float]]:
    """Run backend.data_engine.clean_track_trajectory on exported tracks, indexed by (frame_id, track_id).

    Assigns each track its majority role so single-frame YOLO role flickers (e.g. goalkeeper/player)
    do not block trajectory cleaning.
    """
    raw_by_tid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in frames_jsonl.open(encoding="utf-8"):
        row = json.loads(line)
        fid = int(row["frame_id"])
        ts = float(row["timestamp_s"])
        for p in row.get("players", []):
            tid = p.get("track_id")
            if tid is None:
                continue
            raw_by_tid[int(tid)].append(
                {
                    "frame_id": fid,
                    "timestamp_s": ts,
                    "role": str(p["role"]),
                    "team_id": p.get("team_id"),
                    "pitch_position": p.get("pitch_position"),
                    "position_source": str(p["position_source"]),
                    "position_confidence": p.get("position_confidence"),
                }
            )

    lookup: dict[tuple[int, int], tuple[float, float]] = {}
    for tid, items in raw_by_tid.items():
        items.sort(key=lambda r: r["frame_id"])
        # Deduplicate any identical frame_id defensively and use majority role
        maj_role = Counter(r["role"] for r in items).most_common(1)[0][0]
        seen_fids: set[int] = set()
        samples: list[TrackSample] = []
        for r in items:
            if r["frame_id"] in seen_fids:
                continue
            seen_fids.add(r["frame_id"])
            pos = r["pitch_position"]
            px = None if pos is None else float(pos[0])
            py = None if pos is None else float(pos[1])
            samples.append(
                TrackSample(
                    frame_id=r["frame_id"],
                    timestamp_s=r["timestamp_s"],
                    track_id=tid,
                    role=maj_role,
                    team_id=r["team_id"],
                    pitch_x_m=px,
                    pitch_y_m=py,
                    position_source=r["position_source"],
                    position_confidence=r["position_confidence"],
                )
            )
        if not samples:
            continue
        series = TrackSeries(track_id=tid, role=maj_role, samples=samples)
        cleaned = clean_track_trajectory(series)
        for sample in cleaned:
            if sample.clean_x_m is not None and sample.clean_y_m is not None:
                lookup[(int(sample.frame_id), tid)] = (float(sample.clean_x_m), float(sample.clean_y_m))
    return lookup


def _evaluate_ball_mode(
    labeled_frames: list[int],
    gt_balls: dict[int, list[dict[str, Any]]],
    pred_frames: dict[int, dict[str, Any]],
    include_estimated: bool,
    dist_threshold_px: float = 25.0,
    pitch_length_m: float = 120.0,
    pitch_width_m: float = 70.0,
) -> dict[str, Any]:
    gt_count = pred_count = tp = fp = fn = 0
    pix_errs: list[float] = []
    pitch_errs: list[float] = []

    for fid in labeled_frames:
        gts = gt_balls.get(fid, [])
        gt_ball = gts[0] if gts else None
        if gt_ball is not None:
            gt_count += 1

        row = pred_frames.get(fid)
        b_pred = row.get("ball") if row else None
        pred_center = None
        pred_pitch = None
        if isinstance(b_pred, dict):
            src = b_pred.get("tracking_source") or ("OBSERVED" if b_pred.get("detected") else "MISSING")
            valid_pred = (src == "OBSERVED") or (include_estimated and src == "ESTIMATED")
            if valid_pred:
                if b_pred.get("bbox_xyxy") is not None:
                    x1, y1, x2, y2 = b_pred["bbox_xyxy"]
                    pred_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
                elif b_pred.get("pixel_position") is not None:
                    pred_center = (float(b_pred["pixel_position"][0]), float(b_pred["pixel_position"][1]))
                if b_pred.get("pitch_position") is not None:
                    pred_pitch = (float(b_pred["pitch_position"][0]), float(b_pred["pitch_position"][1]))

        if pred_center is not None:
            pred_count += 1

        if gt_ball is not None and pred_center is not None:
            gx, gy = gt_ball["center_xy"]
            d = float(np.hypot(pred_center[0] - gx, pred_center[1] - gy))
            if d <= dist_threshold_px:
                tp += 1
                pix_errs.append(d)
                if gt_ball["pitch_xy"] is not None and pred_pitch is not None:
                    px_sn, py_sn = roboflow_to_soccernet_normalized(
                        pred_pitch[0], pred_pitch[1], pitch_length_m, pitch_width_m
                    )
                    pitch_errs.append(float(np.hypot(px_sn - gt_ball["pitch_xy"][0], py_sn - gt_ball["pitch_xy"][1])))
            else:
                fp += 1
                fn += 1
        elif gt_ball is not None:
            fn += 1
        elif pred_center is not None:
            fp += 1

    res = _prf(tp, fp, fn)
    res.update(
        {
            "ball_gt_frames": gt_count,
            "ball_pred_frames": pred_count,
            "ball_pixel_mae_px": round(float(np.mean(pix_errs)), 2) if pix_errs else None,
            "ball_pitch_mae_m": round(float(np.mean(pitch_errs)), 3) if pitch_errs else None,
            "ball_pitch_pairs": len(pitch_errs),
        }
    )
    return res


def evaluate_clip_gsr(
    frames_jsonl: Path,
    labels_json: Path,
    iou_threshold: float = 0.5,
    ball_dist_threshold_px: float = 25.0,
) -> dict[str, Any]:
    """Evaluate one clip's exported frames.jsonl against its SoccerNet Labels-GameState.json."""
    frames_jsonl = Path(frames_jsonl)
    labels_json = Path(labels_json)

    # Auto-detect pitch dimensions from sibling run_summary.json (105x68 for Phase 04+, 120x70 for Phase 02)
    pitch_length_m, pitch_width_m = 120.0, 70.0
    summary_path = frames_jsonl.parent / "run_summary.json"
    if summary_path.is_file():
        summary_doc = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_doc.get("pitch_length_m") is not None and summary_doc.get("pitch_width_m") is not None:
            pitch_length_m = float(summary_doc["pitch_length_m"])
            pitch_width_m = float(summary_doc["pitch_width_m"])

    labeled_set, gt_people, gt_balls = _load_gsr_gt(labels_json)
    pred_frames: dict[int, dict[str, Any]] = {}
    for line in frames_jsonl.open(encoding="utf-8"):
        row = json.loads(line)
        pred_frames[int(row["frame_id"])] = row

    eval_frames = sorted(fid for fid in labeled_set if fid in pred_frames)
    cleaned_lookup = _build_cleaned_lookup(frames_jsonl)

    # 1. Detection counters
    det_all_tp = det_all_fp = det_all_fn = 0
    det_pl_tp = det_pl_fp = det_pl_fn = 0

    # 2. Tracking state
    total_gt_track_obs = 0
    total_pred_track_obs = 0
    gt_tracks_seen: set[int] = set()
    pred_tracks_seen: set[int] = set()
    gt_to_pred_counts: dict[tuple[int, int], int] = defaultdict(int)
    gt_matched_preds: dict[int, set[int]] = defaultdict(set)
    last_pred_for_gt: dict[int, int] = {}
    id_switches = 0
    matched_transitions = 0

    # 3. Team state
    gt_team_matched = 0
    team_known = 0
    team_unknown = 0
    team_dir0_ok = 0  # 0->left, 1->right
    team_dir1_ok = 0  # 0->right, 1->left

    # 4. Pitch coordinate error accumulators
    gt_pitch_pairs = 0
    pred_pitch_pairs = 0
    dx_norm_all, dy_norm_all = [], []
    dx_norm_obs, dy_norm_obs = [], []
    dx_norm_est, dy_norm_est = [], []
    dx_raw_all, dy_raw_all = [], []
    dx_clean, dy_clean = [], []

    for fid in eval_frames:
        gts = gt_people.get(fid, [])
        preds = pred_frames[fid].get("players", [])

        gt_boxes = np.array([g["xyxy"] for g in gts], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.array([p["bbox_xyxy"] for p in preds], dtype=np.float64).reshape(-1, 4)

        matches = match_boxes_iou(gt_boxes, pred_boxes, iou_threshold=iou_threshold)
        det_all_tp += len(matches)
        det_all_fp += len(preds) - len(matches)
        det_all_fn += len(gts) - len(matches)

        # Outfield-only detection matching
        gt_pl = [g for g in gts if g["category_id"] == GT_PLAYER_CAT]
        pred_pl = [p for p in preds if int(p["class_id"]) == PRED_PLAYER_CLASS]
        gt_pl_boxes = np.array([g["xyxy"] for g in gt_pl], dtype=np.float64).reshape(-1, 4)
        pred_pl_boxes = np.array([p["bbox_xyxy"] for p in pred_pl], dtype=np.float64).reshape(-1, 4)
        pl_matches = match_boxes_iou(gt_pl_boxes, pred_pl_boxes, iou_threshold=iou_threshold)
        det_pl_tp += len(pl_matches)
        det_pl_fp += len(pred_pl) - len(pl_matches)
        det_pl_fn += len(gt_pl) - len(pl_matches)

        # Track counts for IDF1 denominators
        for g in gts:
            if g["track_id"] is not None:
                total_gt_track_obs += 1
                gt_tracks_seen.add(int(g["track_id"]))
        for p in preds:
            if p.get("track_id") is not None:
                total_pred_track_obs += 1
                pred_tracks_seen.add(int(p["track_id"]))

        # Per-match Tracking, Team, and Pitch Coordinate evaluation
        for gi, pi, _iou in matches:
            g = gts[gi]
            p = preds[pi]

            # Tracking
            g_tid = g["track_id"]
            p_tid = p.get("track_id")
            if g_tid is not None and p_tid is not None:
                g_tid_i, p_tid_i = int(g_tid), int(p_tid)
                gt_to_pred_counts[(g_tid_i, p_tid_i)] += 1
                gt_matched_preds[g_tid_i].add(p_tid_i)
                if g_tid_i in last_pred_for_gt:
                    matched_transitions += 1
                    if last_pred_for_gt[g_tid_i] != p_tid_i:
                        id_switches += 1
                last_pred_for_gt[g_tid_i] = p_tid_i

            # Team (outfield players with GT left/right)
            if g["category_id"] == GT_PLAYER_CAT and g["team"] in ("left", "right"):
                gt_team_matched += 1
                pt = p.get("team_id")
                if pt in (0, 1):
                    team_known += 1
                    if (pt == 0 and g["team"] == "left") or (pt == 1 and g["team"] == "right"):
                        team_dir0_ok += 1
                    if (pt == 0 and g["team"] == "right") or (pt == 1 and g["team"] == "left"):
                        team_dir1_ok += 1
                else:
                    team_unknown += 1

            # Pitch Coordinates
            if g["pitch_xy"] is not None:
                gt_pitch_pairs += 1
                gx_m, gy_m = g["pitch_xy"]
                p_pos = p.get("pitch_position")
                p_src = p.get("position_source")
                if p_pos is not None and p_src in ("OBSERVED", "ESTIMATED"):
                    pred_pitch_pairs += 1
                    x_rf, y_rf = float(p_pos[0]), float(p_pos[1])
                    nx, ny = roboflow_to_soccernet_normalized(x_rf, y_rf, pitch_length_m, pitch_width_m)
                    dx_n, dy_n = nx - gx_m, ny - gy_m
                    dx_norm_all.append(dx_n)
                    dy_norm_all.append(dy_n)
                    if p_src == "OBSERVED":
                        dx_norm_obs.append(dx_n)
                        dy_norm_obs.append(dy_n)
                    else:
                        dx_norm_est.append(dx_n)
                        dy_norm_est.append(dy_n)

                    rx, ry = roboflow_to_soccernet_raw_centered(x_rf, y_rf, pitch_length_m, pitch_width_m)
                    dx_raw_all.append(rx - gx_m)
                    dy_raw_all.append(ry - gy_m)

                # Cleaned trajectory lookup
                if p_tid is not None:
                    c_xy = cleaned_lookup.get((fid, int(p_tid)))
                    if c_xy is not None:
                        cx_n, cy_n = roboflow_to_soccernet_normalized(c_xy[0], c_xy[1], pitch_length_m, pitch_width_m)
                        dx_clean.append(cx_n - gx_m)
                        dy_clean.append(cy_n - gy_m)

    # Compute exact IDF1 via optimal 1-to-1 GT<->Pred track assignment
    gt_list = sorted(gt_tracks_seen)
    pred_list = sorted(pred_tracks_seen)
    idtp = 0
    if gt_list and pred_list:
        gt_idx = {tid: i for i, tid in enumerate(gt_list)}
        pred_idx = {tid: j for j, tid in enumerate(pred_list)}
        mat = np.zeros((len(gt_list), len(pred_list)), dtype=np.int64)
        for (gt_t, pr_t), cnt in gt_to_pred_counts.items():
            mat[gt_idx[gt_t], pred_idx[pr_t]] = cnt
        r_ind, c_ind = linear_sum_assignment(-mat)
        idtp = int(mat[r_ind, c_ind].sum())

    idfp = max(0, total_pred_track_obs - idtp)
    idfn = max(0, total_gt_track_obs - idtp)
    id_prec = idtp / (idtp + idfp) if (idtp + idfp) > 0 else None
    id_rec = idtp / (idtp + idfn) if (idtp + idfn) > 0 else None
    idf1 = (2 * idtp / (2 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else None

    mean_frag = (
        float(np.mean([len(s) for s in gt_matched_preds.values()]))
        if gt_matched_preds
        else None
    )

    if team_dir0_ok >= team_dir1_ok:
        team_correct = team_dir0_ok
        orientation = "0->left,1->right"
    else:
        team_correct = team_dir1_ok
        orientation = "0->right,1->left"

    return {
        "labeled_frames": len(eval_frames),
        "detection_people": _prf(det_all_tp, det_all_fp, det_all_fn),
        "detection_outfield": _prf(det_pl_tp, det_pl_fp, det_pl_fn),
        "tracking": {
            "id_switches": int(id_switches),
            "matched_transitions": int(matched_transitions),
            "id_switch_rate_pct": round(100.0 * id_switches / matched_transitions, 3) if matched_transitions else None,
            "gt_unique_tracks": len(gt_tracks_seen),
            "pred_unique_tracks": len(pred_tracks_seen),
            "mean_pred_tracks_per_gt": None if mean_frag is None else round(mean_frag, 2),
            "idtp": idtp,
            "idfp": idfp,
            "idfn": idfn,
            "id_precision": None if id_prec is None else round(id_prec, 4),
            "id_recall": None if id_rec is None else round(id_rec, 4),
            "idf1": None if idf1 is None else round(idf1, 4),
        },
        "team": {
            "gt_team_labeled_matched": gt_team_matched,
            "known_predictions": team_known,
            "unknown_predictions": team_unknown,
            "team_coverage_pct": round(100.0 * team_known / gt_team_matched, 2) if gt_team_matched else None,
            "team_unknown_pct": round(100.0 * team_unknown / gt_team_matched, 2) if gt_team_matched else None,
            "team_accuracy_pct": round(100.0 * team_correct / team_known, 2) if team_known else None,
            "mapped_orientation": orientation if team_known else None,
        },
        "ball": {
            "observed_only": _evaluate_ball_mode(
                eval_frames, gt_balls, pred_frames, include_estimated=False,
                dist_threshold_px=ball_dist_threshold_px,
                pitch_length_m=pitch_length_m, pitch_width_m=pitch_width_m,
            ),
            "observed_plus_estimated": _evaluate_ball_mode(
                eval_frames, gt_balls, pred_frames, include_estimated=True,
                dist_threshold_px=ball_dist_threshold_px,
                pitch_length_m=pitch_length_m, pitch_width_m=pitch_width_m,
            ),
        },
        "pitch_coordinates": {
            "source_pitch_dimensions_m": [pitch_length_m, pitch_width_m],
            "gt_valid_pitch_pairs": gt_pitch_pairs,
            "pred_valid_pitch_pairs": pred_pitch_pairs,
            "coord_coverage_pct": round(100.0 * pred_pitch_pairs / gt_pitch_pairs, 2) if gt_pitch_pairs else None,
            "normalized_105x68_all": _coord_stats(dx_norm_all, dy_norm_all),
            "normalized_105x68_observed": _coord_stats(dx_norm_obs, dy_norm_obs),
            "normalized_105x68_estimated": _coord_stats(dx_norm_est, dy_norm_est),
            "raw_120x70_all": _coord_stats(dx_raw_all, dy_raw_all),
            "cleaned_trajectory_105x68": _coord_stats(dx_clean, dy_clean),
        },
    }
