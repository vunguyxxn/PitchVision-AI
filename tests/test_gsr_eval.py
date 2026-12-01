"""100% CPU unit tests for SoccerNet GSR ground-truth evaluator."""
import json
from pathlib import Path

import numpy as np
import pytest

from backend.cv.evaluation import (
    evaluate_clip_gsr,
    match_boxes_iou,
    roboflow_to_soccernet_normalized,
    roboflow_to_soccernet_raw_centered,
)


def test_coordinate_conversions():
    assert roboflow_to_soccernet_normalized(60.0, 35.0) == pytest.approx((0.0, 0.0))
    assert roboflow_to_soccernet_normalized(0.0, 0.0) == pytest.approx((-52.5, -34.0))
    assert roboflow_to_soccernet_normalized(120.0, 70.0) == pytest.approx((52.5, 34.0))
    # Exact FIFA 105x68 centering
    assert roboflow_to_soccernet_normalized(52.5, 34.0, 105.0, 68.0) == pytest.approx((0.0, 0.0))
    assert roboflow_to_soccernet_normalized(105.0, 68.0, 105.0, 68.0) == pytest.approx((52.5, 34.0))
    assert roboflow_to_soccernet_raw_centered(60.0, 35.0) == pytest.approx((0.0, 0.0))
    assert roboflow_to_soccernet_raw_centered(120.0, 70.0) == pytest.approx((60.0, 35.0))


def test_match_boxes_iou_one_to_one_and_threshold():
    gt = np.array([[0, 0, 100, 100], [200, 200, 300, 300]], dtype=float)
    pred = np.array([[5, 5, 105, 105], [200, 200, 220, 220]], dtype=float)  # second has IoU << 0.5
    matches = match_boxes_iou(gt, pred, iou_threshold=0.5)
    assert len(matches) == 1
    assert matches[0][0] == 0 and matches[0][1] == 0 and matches[0][2] > 0.8


def test_evaluate_clip_gsr_full_metrics_and_flipped_team_permutation(tmp_path):
    # Build 3-frame synthetic GSR GT (frame 2 unlabeled -> must be skipped!)
    gt_doc = {
        "images": [
            {"image_id": "1", "file_name": "000001.jpg", "is_labeled": True, "has_labeled_person": True},
            {"image_id": "2", "file_name": "000002.jpg", "is_labeled": True, "has_labeled_person": True},
            {"image_id": "3", "file_name": "000003.jpg", "is_labeled": False, "has_labeled_person": False},
        ],
        "annotations": [
            # Frame 0: player track 10 (left) at center (0,0), player track 20 (right) at (10.5, 0), ball at (500, 500)
            {
                "supercategory": "object", "image_id": "1", "track_id": 10, "category_id": 1,
                "attributes": {"role": "player", "team": "left"},
                "bbox_image": {"x": 100, "y": 100, "w": 50, "h": 100, "x_center": 125, "y_center": 150},
                "bbox_pitch": {"x_bottom_middle": 0.0, "y_bottom_middle": 0.0},
            },
            {
                "supercategory": "object", "image_id": "1", "track_id": 20, "category_id": 1,
                "attributes": {"role": "player", "team": "right"},
                "bbox_image": {"x": 300, "y": 100, "w": 50, "h": 100, "x_center": 325, "y_center": 150},
                "bbox_pitch": {"x_bottom_middle": 10.5, "y_bottom_middle": 0.0},
            },
            {
                "supercategory": "object", "image_id": "1", "track_id": 99, "category_id": 4,
                "attributes": {"role": "ball", "team": None},
                "bbox_image": {"x": 495, "y": 495, "w": 10, "h": 10, "x_center": 500, "y_center": 500},
                "bbox_pitch": {"x_bottom_middle": 0.0, "y_bottom_middle": 0.0},
            },
            # Frame 1: same two players + ball
            {
                "supercategory": "object", "image_id": "2", "track_id": 10, "category_id": 1,
                "attributes": {"role": "player", "team": "left"},
                "bbox_image": {"x": 102, "y": 100, "w": 50, "h": 100, "x_center": 127, "y_center": 150},
                "bbox_pitch": {"x_bottom_middle": 0.0, "y_bottom_middle": 0.0},
            },
            {
                "supercategory": "object", "image_id": "2", "track_id": 20, "category_id": 1,
                "attributes": {"role": "player", "team": "right"},
                "bbox_image": {"x": 302, "y": 100, "w": 50, "h": 100, "x_center": 327, "y_center": 150},
                "bbox_pitch": {"x_bottom_middle": 10.5, "y_bottom_middle": 0.0},
            },
            {
                "supercategory": "object", "image_id": "2", "track_id": 99, "category_id": 4,
                "attributes": {"role": "ball", "team": None},
                "bbox_image": {"x": 505, "y": 495, "w": 10, "h": 10, "x_center": 510, "y_center": 500},
                "bbox_pitch": {"x_bottom_middle": 0.0, "y_bottom_middle": 0.0},
            },
        ],
    }
    labels_path = tmp_path / "Labels-GameState.json"
    labels_path.write_text(json.dumps(gt_doc), encoding="utf-8")

    # Predictions:
    # - Flipped team labels: team_id=1 for left, team_id=0 for right -> optimal permutation gives 100% accuracy!
    # - Deliberate ID switch on GT track 10 between frame 0 (pred 1) and frame 1 (pred 2)
    # - Ball OBSERVED on frame 0, ESTIMATED (coasted) on frame 1 -> observed recall=0.5, obs+est recall=1.0!
    # - Pitch coords: (60, 35) -> (0, 0) exact; (72, 35) -> (10.5, 0) exact in 105x68, +1.5m error in raw 120x70!
    frames = [
        {
            "frame_id": 0, "timestamp_s": 0.0,
            "calibration": {"valid": True, "status": "OK", "num_keypoints": 8, "source": "OBSERVED"},
            "players": [
                {"track_id": 1, "class_id": 2, "role": "player", "team_id": 1, "bbox_xyxy": [100, 100, 150, 200],
                 "pixel_position": [125, 200], "pitch_position": [60.0, 35.0], "calibration_valid": True, "position_source": "OBSERVED"},
                {"track_id": 5, "class_id": 2, "role": "player", "team_id": 0, "bbox_xyxy": [300, 100, 350, 200],
                 "pixel_position": [325, 200], "pitch_position": [72.0, 35.0], "calibration_valid": True, "position_source": "OBSERVED"},
            ],
            "ball": {"detected": True, "tracking_source": "OBSERVED", "bbox_xyxy": [495, 495, 505, 505],
                     "pixel_position": [500, 500], "pitch_position": [60.0, 35.0], "position_source": "OBSERVED"},
            "keypoints_xy": [],
        },
        {
            "frame_id": 1, "timestamp_s": 0.04,
            "calibration": {"valid": True, "status": "RECOVERED_FLOW", "num_keypoints": 2, "source": "ESTIMATED"},
            "players": [
                {"track_id": 2, "class_id": 2, "role": "player", "team_id": 1, "bbox_xyxy": [102, 100, 152, 200],
                 "pixel_position": [127, 200], "pitch_position": [60.0, 35.0], "calibration_valid": True, "position_source": "ESTIMATED"},
                {"track_id": 5, "class_id": 2, "role": "player", "team_id": None, "bbox_xyxy": [302, 100, 352, 200],
                 "pixel_position": [327, 200], "pitch_position": [72.0, 35.0], "calibration_valid": True, "position_source": "ESTIMATED"},
            ],
            "ball": {"detected": False, "tracking_source": "ESTIMATED", "bbox_xyxy": None,
                     "pixel_position": [512, 500], "pitch_position": [60.0, 35.0], "position_source": "ESTIMATED"},
            "keypoints_xy": [],
        },
        {
            "frame_id": 2, "timestamp_s": 0.08,
            "calibration": {"valid": False, "status": "INSUFFICIENT_KEYPOINTS", "num_keypoints": 0, "source": "MISSING"},
            "players": [], "ball": None, "keypoints_xy": [],
        },
    ]
    frames_path = tmp_path / "frames.jsonl"
    frames_path.write_text("\n".join(json.dumps(r) for r in frames) + "\n", encoding="utf-8")

    res = evaluate_clip_gsr(frames_path, labels_path)
    assert res["labeled_frames"] == 2
    assert res["detection_people"]["f1"] == 1.0
    assert res["tracking"]["id_switches"] == 1
    assert res["tracking"]["idf1"] == pytest.approx(0.75)
    assert res["team"]["team_accuracy_pct"] == 100.0
    assert res["team"]["mapped_orientation"] == "0->right,1->left"
    assert res["team"]["team_unknown_pct"] == 25.0
    assert res["ball"]["observed_only"]["recall"] == 0.5
    assert res["ball"]["observed_plus_estimated"]["recall"] == 1.0
    assert res["pitch_coordinates"]["normalized_105x68_all"]["mae_m"] == 0.0
    assert res["pitch_coordinates"]["raw_120x70_all"]["mae_m"] == pytest.approx(0.75)
    assert res["pitch_coordinates"]["normalized_105x68_estimated"]["count"] == 2
    assert res["pitch_coordinates"]["cleaned_trajectory_105x68"]["mae_m"] == 0.0


def test_evaluate_clip_gsr_empty_returns_honest_none(tmp_path):
    labels_path = tmp_path / "Labels-GameState.json"
    labels_path.write_text(json.dumps({"images": [], "annotations": []}), encoding="utf-8")
    frames_path = tmp_path / "frames.jsonl"
    frames_path.write_text("", encoding="utf-8")
    res = evaluate_clip_gsr(frames_path, labels_path)
    assert res["labeled_frames"] == 0
    assert res["detection_people"]["f1"] is None
    assert res["tracking"]["idf1"] is None
    assert res["team"]["team_accuracy_pct"] is None
    assert res["pitch_coordinates"]["normalized_105x68_all"]["mae_m"] is None
