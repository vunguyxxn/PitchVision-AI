"""Project-relative configuration and explicit validation boundaries."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODES = ('player_detection', 'ball_detection', 'pitch_detection',
         'player_tracking', 'team_classification', 'radar')
REQUIRED_MODELS = {
    'player_detection': ('player',), 'ball_detection': ('ball',),
    'pitch_detection': ('pitch',), 'player_tracking': ('player',),
    'team_classification': ('player', 'team_features'),
    'radar': ('player', 'pitch', 'team_features'),
}


class BaselineBlocked(RuntimeError):
    """An external prerequisite prevents a real baseline run."""


def load_config(path: Path | None = None) -> dict:
    config = yaml.safe_load((path or ROOT / 'configs/models.yaml').read_text('utf-8'))
    if not isinstance(config, dict) or config.get('schema_version') != 1:
        raise ValueError('Unsupported model configuration schema')
    for key in ('upstream', 'models'):
        if not isinstance(config.get(key), dict):
            raise ValueError(f'Missing configuration section: {key}')
    for name in {m for values in REQUIRED_MODELS.values() for m in values}:
        model = config['models'].get(name, {})
        if not all(k in model for k in ('path', 'source', 'download_allowed')):
            raise ValueError(f'Invalid model configuration: {name}')
    return config


def resolve_model(config: dict, name: str) -> Path:
    model = config['models'][name]
    if not model['download_allowed']:
        raise BaselineBlocked(f'{name}: {model["license_status"]}; see THIRD_PARTY_LICENSES.md')
    path = ROOT / model['path']
    if not path.exists():
        raise BaselineBlocked(f'Model unavailable: {path}')
    if path.is_file() and path.stat().st_size == 0:
        raise ValueError(f'Empty model: {path}')
    return path


def detect_device(requested: str = 'auto') -> str:
    import torch
    if requested == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested == 'cuda' and not torch.cuda.is_available():
        raise BaselineBlocked('CUDA requested but unavailable; select cpu explicitly')
    if requested not in ('cpu', 'cuda'):
        raise ValueError(f'Unsupported device: {requested}')
    return requested


def validate_video(path: Path) -> dict:
    import cv2
    if not path.is_file():
        raise FileNotFoundError(f'Video does not exist: {path}')
    capture = cv2.VideoCapture(str(path))
    try:
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not ok or fps <= 0:
            raise ValueError(f'Cannot decode video with valid FPS: {path}')
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return dict(width=frame.shape[1], height=frame.shape[0], fps=fps,
                    frames=count, duration_seconds=count / fps)
    finally:
        capture.release()
