"""Draft thin wrapper around the pinned upstream soccer generators.

Real inference acceptance is pending upstream baseline and model license clearance.
This module contains no replacement detection, tracking or mapping algorithms.
"""
import importlib.util
import logging
import subprocess
from pathlib import Path

from backend.cv.config import BaselineBlocked, REQUIRED_MODELS, load_config, resolve_model

LOG = logging.getLogger(__name__)


def verify_upstream(upstream: Path, commit: str) -> None:
    """Require HEAD == commit and every tracked file byte-identical to its HEAD blob.

    Uses --git-dir only (no chdir into the work tree), so it also works where the
    checkout is readable but not a permitted working directory.
    """
    git = ['git', f'--git-dir={upstream / ".git"}']
    sha = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    if sha != commit:
        raise BaselineBlocked(f'Upstream commit mismatch: {sha}')
    entries = [line.split('\t', 1) for line in
               subprocess.check_output(git + ['ls-tree', '-r', 'HEAD'], text=True).splitlines()]
    for meta, rel in entries:
        expected = meta.split()[2]
        actual = subprocess.check_output(git + ['hash-object', f'--path={rel}', str(upstream / rel)],
                                         text=True).strip()
        if actual != expected:
            raise BaselineBlocked(f'Upstream tracked source has local modifications: {rel}')


class RoboflowAdapter:
    def __init__(self, upstream: Path, device: str, config: dict | None = None):
        self.upstream = upstream.resolve()
        self.device = device
        self.config = config or load_config()
        self.module = None
        self.models = {}
        self.mode = None

    def prepare(self, mode: str) -> None:
        if mode not in REQUIRED_MODELS:
            raise ValueError(f'Unsupported mode: {mode}')
        paths = {name: resolve_model(self.config, name) for name in REQUIRED_MODELS[mode]}
        source = self.upstream / 'examples/soccer/main.py'
        if not source.is_file():
            raise BaselineBlocked(f'Missing upstream example: {source}')
        verify_upstream(self.upstream, self.config['upstream']['commit'])
        spec = importlib.util.spec_from_file_location('pitchvision_upstream_soccer', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name, constant in [('player', 'PLAYER_DETECTION_MODEL_PATH'),
                               ('ball', 'BALL_DETECTION_MODEL_PATH'),
                               ('pitch', 'PITCH_DETECTION_MODEL_PATH')]:
            if name in paths:
                path = str(paths[name])
                LOG.info('Loading %s on %s', name, self.device)
                self.models[path] = module.YOLO(path).to(self.device)
                setattr(module, constant, path)
        # Upstream calls YOLO once per generator. Return the already loaded models.
        module.YOLO = self.models.__getitem__
        if 'team_features' in paths:
            import sports.common.team as team
            team.SIGLIP_MODEL_PATH = str(paths['team_features'])
        self.module, self.mode = module, mode

    def frames(self, source: Path):
        if self.module is None:
            raise RuntimeError('Call prepare(mode) before processing')
        yield from getattr(self.module, f'run_{self.mode}')(str(source), self.device)
