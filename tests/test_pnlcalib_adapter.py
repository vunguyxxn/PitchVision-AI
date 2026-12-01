"""Tests for PnLCalib thin pluggable adapter (CPU geometry tests separated from @pytest.mark.inference)."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.cv.calibration.pnlcalib_adapter import (
    PnLCalibEngine,
    homography_from_cam_params,
    projection_from_cam_params,
)
from backend.cv.calibration.validator import project


def _synthetic_cam_params() -> dict:
    """Synthetic camera looking obliquely down at SoccerNet 105x68 centered pitch."""
    # Camera at (0, +50, -25) looking toward (0, 0, 0) in SoccerNet world coords (Z down)
    rot = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.45, 0.89302855],
            [0.0, -0.89302855, 0.45],
        ],
        dtype=np.float64,
    )
    return {
        "cam_params": {
            "x_focal_length": 1600.0,
            "y_focal_length": 1600.0,
            "principal_point": [960.0, 540.0],
            "position_meters": [0.0, 60.0, -25.0],
            "rotation_matrix": rot.tolist(),
        }
    }


def test_homography_from_cam_params_maps_soccernet_center_to_fifa_cm():
    params = _synthetic_cam_params()
    p_mat = projection_from_cam_params(params)
    h_img_to_fifa_cm = homography_from_cam_params(params)
    assert h_img_to_fifa_cm is not None and h_img_to_fifa_cm.shape == (3, 3)

    # Project SoccerNet center (0, 0, 0) and penalty spot (-41.5, 0, 0) to image pixels via P
    pts_sn = np.array([[0.0, 0.0, 0.0, 1.0], [-41.5, 0.0, 0.0, 1.0], [10.0, 12.0, 0.0, 1.0]])
    img_h = (p_mat @ pts_sn.T).T
    img_px = img_h[:, :2] / img_h[:, 2:3]

    # Map pixels back through H_img_to_fifa_cm -> must land on exact FIFA cm ([5250, 3400], [1100, 3400], [6250, 4600])
    fifa_cm = project(h_img_to_fifa_cm, img_px)
    expected = np.array([[5250.0, 3400.0], [1100.0, 3400.0], [6250.0, 4600.0]])
    np.testing.assert_allclose(fifa_cm, expected, atol=1e-4)


def test_homography_from_cam_params_rejects_invalid_dict():
    assert homography_from_cam_params({}) is None
    bad = _synthetic_cam_params()
    bad["cam_params"]["x_focal_length"] = 0.0
    assert homography_from_cam_params(bad) is None


def test_pnlcalib_engine_stride_and_lk_fallback_cpu():
    """Verify calib_stride=2 bridges odd frames via real CPU LK flow and enforces recovery cap."""
    rng = np.random.default_rng(7)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (360, 640), dtype=np.uint8), (5, 5), 0.7)
    frame0 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    pan = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, 2.0], [0.0, 0.0, 1.0]])
    frame1 = cv2.warpPerspective(frame0, pan, (640, 360))

    # Build engine without loading GPU weights; inject synthetic _infer_frame_params
    engine = PnLCalibEngine(device="cpu", calib_stride=2, _skip_model_load=True)
    params = _synthetic_cam_params()
    calls = {"n": 0}

    def fake_infer(_frame):
        calls["n"] += 1
        return params, 18

    engine._infer_frame_params = fake_infer

    r0 = engine.update(frame0)
    assert r0.valid and r0.status == "OK" and r0.source == "OBSERVED" and calls["n"] == 1

    # Frame 1 is skipped by calib_stride=2 -> bridged via LK optical flow as ESTIMATED
    r1 = engine.update(frame1)
    assert r1.valid and r1.status == "RECOVERED_FLOW" and r1.source == "ESTIMATED" and calls["n"] == 1

    # On blank scene cut after dropout, LK fails -> honest MISSING with None homography
    engine._infer_frame_params = lambda _f: (None, 0)
    r2 = engine.update(np.zeros_like(frame0))
    assert not r2.valid and r2.source == "MISSING" and r2.homography is None
    coords, srcs = engine.project_points_m(np.array([[320.0, 180.0]]), r2)
    assert coords == [None] and srcs == ["MISSING"]


@pytest.mark.inference
def test_pnlcalib_real_single_frame_sngs060():
    video = os.environ.get("PITCHVISION_TEST_VIDEO")
    if not video:
        pytest.skip("PITCHVISION_TEST_VIDEO required for real PnLCalib inference test")
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    assert ok
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = PnLCalibEngine(device=device, half=(device == "cuda"))
    res = engine.update(frame)
    assert res.valid and res.status == "OK" and res.source == "OBSERVED"
    assert res.homography is not None and res.homography.shape == (3, 3)
    coords, srcs = engine.project_points_m(np.array([[frame.shape[1] * 0.5, frame.shape[0] * 0.5]]), res)
    assert srcs == ["OBSERVED"] and coords[0] is not None
