"""Thin pluggable adapter wrapping mguti97/PnLCalib (GPL-2.0-or-later) as a PitchVision calibrator.

Isolates all imports of E:/PitchVision-References/PnLCalib inside this adapter so the
external reference repository remains completely unmodified.
Converts PnLCalib's 3D SoccerNet camera projection ([-52.5..52.5] x [-34..34] m, Z=0)
into PitchVision's FIFA 105x68 m ground-plane homography H_img_to_fifa_cm ([0..10500] x [0..6800] cm).
"""
import logging
import os
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import yaml

from backend.cv.calibration.engine import CalibrationResult
from backend.cv.calibration.temporal import TemporalHomographyFilter
from backend.cv.calibration.validator import (
    CalibrationConfig,
    normalize_homography,
    points_array,
    project,
)
from backend.cv.config import ROOT, load_config

LOG = logging.getLogger(__name__)

# Maps SoccerNet centered meters ([-52.5..+52.5], [-34..+34]) to FIFA top-left cm ([0..10500], [0..6800]).
_T_SN_M_TO_FIFA_CM = np.array(
    [
        [100.0, 0.0, 5250.0],
        [0.0, 100.0, 3400.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

PNLCALIB_PITCH_NOTE = (
    "PnLCalib 3D point-and-line calibration on FIFA 105.0 x 68.0 m SoccerNet template "
    "(not measured stadium dimensions)."
)


def projection_from_cam_params(final_params_dict: dict[str, Any]) -> np.ndarray:
    """Build 3x4 projection matrix P = K @ R @ [I | -t] from PnLCalib cam_params."""
    cam_params = final_params_dict["cam_params"]
    fx = float(cam_params["x_focal_length"])
    fy = float(cam_params["y_focal_length"])
    cx, cy = [float(v) for v in cam_params["principal_point"]]
    pos = np.asarray(cam_params["position_meters"], dtype=np.float64)
    rot = np.asarray(cam_params["rotation_matrix"], dtype=np.float64)

    it = np.eye(4, dtype=np.float64)[:-1]
    it[:, -1] = -pos
    q = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    return q @ (rot @ it)


def homography_from_cam_params(final_params_dict: dict[str, Any]) -> np.ndarray | None:
    """Convert PnLCalib 3D camera parameters to ground-plane H_img_to_fifa_cm (3x3)."""
    try:
        p_mat = projection_from_cam_params(final_params_dict)
        # Ground plane Z = 0: columns [0, 1, 3] map [X_sn_m, Y_sn_m, 1] -> [u, v, w]
        h_sn_to_img = p_mat[:, [0, 1, 3]]
        if not np.isfinite(h_sn_to_img).all() or np.linalg.matrix_rank(h_sn_to_img) != 3:
            return None
        h_img_to_sn = np.linalg.inv(h_sn_to_img)
        h_img_to_fifa_cm = normalize_homography(_T_SN_M_TO_FIFA_CM @ h_img_to_sn)
        if not np.isfinite(h_img_to_fifa_cm).all():
            return None
        return h_img_to_fifa_cm
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return None


def _ensure_pnlcalib_on_path(checkout: Path) -> None:
    path_str = str(checkout.resolve())
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


class PnLCalibEngine:
    """Pluggable 3D point-and-line calibrator with bounded LK optical-flow fallback."""

    def __init__(
        self,
        device: str = "cuda",
        half: bool = False,
        pnl_refine: bool = True,
        kp_threshold: float = 0.3434,
        line_threshold: float = 0.7867,
        calib_stride: int = 1,
        config: CalibrationConfig | None = None,
        pnlcalib_root: Path | None = None,
        weights_kp: Path | None = None,
        weights_lines: Path | None = None,
        _skip_model_load: bool = False,
    ) -> None:
        if calib_stride < 1:
            raise ValueError("calib_stride must be >= 1")
        self.device = device
        self.half = bool(half and device == "cuda")
        self.pnl_refine = bool(pnl_refine)
        self.kp_threshold = float(kp_threshold)
        self.line_threshold = float(line_threshold)
        self.calib_stride = int(calib_stride)
        self.config = config or CalibrationConfig(pitch_length_cm=10500.0, pitch_width_cm=6800.0)
        self.temporal = TemporalHomographyFilter(self.config)
        self._frame_counter = 0
        self._cam = None
        self._cam_wh: tuple[int, int] | None = None

        self._model_kp = None
        self._model_l = None
        self._fn_kp = None
        self._fn_l = None
        self._fn_complete = None
        self._fn_coords_to_dict = None
        self._calib_cls = None

        if not _skip_model_load:
            self._load_models(pnlcalib_root, weights_kp, weights_lines)

    def _load_models(
        self,
        pnlcalib_root: Path | None,
        weights_kp: Path | None,
        weights_lines: Path | None,
    ) -> None:
        import torch

        cfg_yaml = load_config()
        pnl_section = cfg_yaml.get("pnlcalib", {})
        root = Path(
            pnlcalib_root
            or os.environ.get("PITCHVISION_PNLCALIB", pnl_section.get("local_checkout", "E:/PitchVision-References/PnLCalib"))
        )
        if not root.is_dir():
            raise FileNotFoundError(f"PnLCalib checkout not found: {root}")
        kp_path = Path(weights_kp or (ROOT / pnl_section["weights"]["kp"]["path"]))
        lines_path = Path(weights_lines or (ROOT / pnl_section["weights"]["lines"]["path"]))
        if not kp_path.is_file() or not lines_path.is_file():
            raise FileNotFoundError(f"PnLCalib weights missing: {kp_path}, {lines_path}")

        _ensure_pnlcalib_on_path(root)
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_cls_net_l
        from utils.utils_calib import FramebyFrameCalib
        from utils.utils_heatmap import (
            complete_keypoints,
            coords_to_dict,
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
        )

        cfg_kp = yaml.safe_load((root / "config/hrnetv2_w48.yaml").read_text(encoding="utf-8"))
        cfg_l = yaml.safe_load((root / "config/hrnetv2_w48_l.yaml").read_text(encoding="utf-8"))

        LOG.info("Loading PnLCalib SV_kp on %s (half=%s): %s", self.device, self.half, kp_path.name)
        model_kp = get_cls_net(cfg_kp)
        model_kp.load_state_dict(torch.load(str(kp_path), map_location=self.device, weights_only=True))
        model_kp.to(self.device).eval()

        LOG.info("Loading PnLCalib SV_lines on %s (half=%s): %s", self.device, self.half, lines_path.name)
        model_l = get_cls_net_l(cfg_l)
        model_l.load_state_dict(torch.load(str(lines_path), map_location=self.device, weights_only=True))
        model_l.to(self.device).eval()

        if self.half:
            model_kp.half()
            model_l.half()

        self._model_kp = model_kp
        self._model_l = model_l
        self._fn_kp = get_keypoints_from_heatmap_batch_maxpool
        self._fn_l = get_keypoints_from_heatmap_batch_maxpool_l
        self._fn_complete = complete_keypoints
        self._fn_coords_to_dict = coords_to_dict
        self._calib_cls = FramebyFrameCalib

    def reset(self) -> None:
        self.temporal.reset()
        self._frame_counter = 0

    def _infer_frame_params(self, frame_bgr: np.ndarray) -> tuple[dict[str, Any] | None, int]:
        import torch

        h_orig, w_orig = frame_bgr.shape[:2]
        if self._cam is None or self._cam_wh != (w_orig, h_orig):
            self._cam = self._calib_cls(iwidth=w_orig, iheight=h_orig, denormalize=True)
            self._cam_wh = (w_orig, h_orig)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if w_orig != 960 or h_orig != 540:
            rgb = cv2.resize(rgb, (960, 540), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(self.device)
        if self.half:
            tensor = tensor.half()

        with torch.no_grad():
            heatmaps = self._model_kp(tensor).float()
            heatmaps_l = self._model_l(tensor).float()

        kp_coords = self._fn_kp(heatmaps[:, :-1, :, :])
        line_coords = self._fn_l(heatmaps_l[:, :-1, :, :])
        kp_dict = self._fn_coords_to_dict(kp_coords, threshold=self.kp_threshold)
        lines_dict = self._fn_coords_to_dict(line_coords, threshold=self.line_threshold)
        kp_dict, lines_dict = self._fn_complete(kp_dict[0], lines_dict[0], w=960, h=540, normalize=True)

        self._cam.update(kp_dict, lines_dict)
        final_params = self._cam.heuristic_voting(refine_lines=self.pnl_refine)
        return final_params, len(kp_dict)

    def update(self, frame_bgr: np.ndarray, force_run: bool = False) -> CalibrationResult:
        gray, scale = self.temporal.prepare_frame(frame_bgr)
        state = self.temporal
        should_run = (
            force_run
            or self.calib_stride == 1
            or state.last_homography is None
            or (self._frame_counter % self.calib_stride == 0)
        )
        self._frame_counter += 1

        n_kp = 0
        if should_run:
            params, n_kp = self._infer_frame_params(frame_bgr)
            h_mat = None if params is None else homography_from_cam_params(params)
            if h_mat is not None:
                # Reject impossible > max_camera_center_jump_m single-frame camera teleports
                teleport = False
                if state.last_homography is not None:
                    h_img, w_img = frame_bgr.shape[:2]
                    center_px = np.array([[w_img * 0.5, h_img * 0.5]], dtype=np.float64)
                    prev_c = project(state.last_homography, center_px)[0]
                    new_c = project(h_mat, center_px)[0]
                    if (
                        np.isfinite(prev_c).all()
                        and np.isfinite(new_c).all()
                        and float(np.linalg.norm(new_c - prev_c)) / 100.0 > self.config.max_camera_center_jump_m
                    ):
                        teleport = True

                if not teleport:
                    state.last_homography = h_mat.copy()
                    state.last_gray, state.last_scale = gray, scale
                    state.gap_count = 0
                    state.last_confidence = 1.0
                    return CalibrationResult(
                        valid=True,
                        status="OK",
                        source="OBSERVED",
                        homography=h_mat.copy(),
                        num_keypoints=n_kp,
                        num_inliers=n_kp,
                        reproj_err_px_median=None,
                        confidence=1.0,
                        pitch_assumption_note=PNLCALIB_PITCH_NOTE,
                    )
                status = "TEMPORAL_TELEPORT_REJECTED"
            else:
                status = "RANSAC_FAILED"
        else:
            status = "INSUFFICIENT_KEYPOINTS"

        # Bounded LK optical-flow fallback (for stride skips or dropped frames)
        if state.last_homography is not None:
            if state.gap_count >= self.config.max_recovery_frames:
                status = "RECOVERY_EXHAUSTED"
            elif (
                state.last_gray is not None
                and state.last_scale is not None
                and np.array_equal(scale, state.last_scale)
            ):
                prev_gray_h = state.last_homography @ np.linalg.inv(scale)
                recovered = state.recover_with_optical_flow(state.last_gray, gray, prev_gray_h)
                if recovered is not None:
                    matrix = normalize_homography(recovered @ scale)
                    state.gap_count += 1
                    conf = float((state.last_confidence or 1.0) * 0.8)
                    state.last_homography = matrix.copy()
                    state.last_gray, state.last_scale = gray, scale
                    state.last_confidence = conf
                    return CalibrationResult(
                        valid=True,
                        status="RECOVERED_FLOW",
                        source="ESTIMATED",
                        homography=matrix.copy(),
                        num_keypoints=n_kp,
                        num_inliers=0,
                        reproj_err_px_median=None,
                        confidence=conf,
                        pitch_assumption_note=PNLCALIB_PITCH_NOTE,
                    )

        self.reset()
        return CalibrationResult(
            valid=False,
            status=status,
            source="MISSING",
            homography=None,
            num_keypoints=n_kp,
            num_inliers=0,
            reproj_err_px_median=None,
            confidence=None,
            pitch_assumption_note=PNLCALIB_PITCH_NOTE,
        )

    def project_points_m(
        self,
        points_px: np.ndarray,
        result: CalibrationResult,
    ) -> tuple[list[list[float] | None], list[str]]:
        points = points_array(points_px)
        if not result.valid or result.homography is None:
            return [None] * len(points), ["MISSING"] * len(points)
        positions = project(result.homography, points)
        margin = self.config.pitch_margin_cm
        usable = (
            np.isfinite(positions).all(axis=1)
            & (positions[:, 0] >= -margin)
            & (positions[:, 0] <= self.config.pitch_length_cm + margin)
            & (positions[:, 1] >= -margin)
            & (positions[:, 1] <= self.config.pitch_width_cm + margin)
        )
        coordinates = [p.tolist() if good else None for p, good in zip(positions / 100.0, usable)]
        sources = [result.source if good else "INVALID" for good in usable]
        return coordinates, sources
