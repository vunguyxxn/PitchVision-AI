"""Single-load local model bundle for the unified CV pipeline."""
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
from typing import Any

from backend.cv.config import ROOT, load_config, resolve_model

LOG = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    device: str
    half: bool
    player_model: Any
    pitch_model: Any
    ball_model: Any | None = None
    team_model_path: Path | None = None
    model_paths: dict[str, str] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        device: str,
        half: bool = False,
        enable_ball: bool = True,
        enable_team: bool = True,
        enable_pitch: bool = True,
        config: dict | None = None,
    ) -> "ModelBundle":
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
        cfg = config or load_config()

        effective_half = bool(half and device == "cuda")
        if half and device != "cuda":
            LOG.warning("--half requested on %s; FP16 is only enabled on CUDA, using FP32", device)

        player_path = resolve_model(cfg, "player")
        pitch_path = resolve_model(cfg, "pitch") if enable_pitch else None
        ball_path = resolve_model(cfg, "ball") if enable_ball else None
        team_path = resolve_model(cfg, "team_features") if enable_team else None

        from ultralytics import YOLO

        LOG.info("Loading player model on %s (half=%s): %s", device, effective_half, player_path.name)
        player_model = YOLO(str(player_path)).to(device)

        pitch_model = None
        if pitch_path is not None:
            LOG.info("Loading pitch model on %s (half=%s): %s", device, effective_half, pitch_path.name)
            pitch_model = YOLO(str(pitch_path)).to(device)

        ball_model = None
        if ball_path is not None:
            LOG.info("Loading ball model on %s (half=%s): %s", device, effective_half, ball_path.name)
            ball_model = YOLO(str(ball_path)).to(device)

        if team_path is not None:
            import sports.common.team as team_mod
            team_mod.SIGLIP_MODEL_PATH = str(team_path)
            LOG.info("Configured local SigLIP path: %s", team_path.name)

        paths = {"player": str(player_path)}
        if pitch_path is not None:
            paths["pitch"] = str(pitch_path)
        if ball_path is not None:
            paths["ball"] = str(ball_path)
        if team_path is not None:
            paths["team_features"] = str(team_path)

        return cls(
            device=device,
            half=effective_half,
            player_model=player_model,
            pitch_model=pitch_model,
            ball_model=ball_model,
            team_model_path=team_path,
            model_paths=paths,
        )
