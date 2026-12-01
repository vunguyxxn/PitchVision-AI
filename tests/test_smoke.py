"""Infrastructure tests. These do not assert football inference success."""
import importlib
import os
from pathlib import Path

import pytest

from backend.cv.config import (BaselineBlocked, ROOT, detect_device, load_config,
                               resolve_model, validate_video)
from backend.cv.adapters.roboflow_adapter import RoboflowAdapter
from backend.cv.pipeline.baseline import main


@pytest.mark.parametrize('name', ['torch', 'torchvision', 'cv2', 'numpy', 'supervision',
                                  'sports.common.ball', 'sports.common.team',
                                  'sports.common.view', 'ultralytics', 'imageio_ffmpeg'])
def test_dependency_import(name):
    importlib.import_module(name)


def test_config_is_pinned():
    config = load_config()
    assert len(config['upstream']['commit']) == 40
    assert set(config['models']) == {'player', 'ball', 'pitch', 'team_features'}


def test_invalid_config(tmp_path):
    path = tmp_path / 'broken.yaml'
    path.write_text('schema_version: 99')
    with pytest.raises(ValueError, match='schema'):
        load_config(path)


def test_actual_device():
    import torch
    expected = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert detect_device() == expected
    assert detect_device('cpu') == 'cpu'
    assert (torch.ones(2, device=expected) + 1).cpu().tolist() == [2, 2]


def test_invalid_device():
    with pytest.raises(ValueError, match='Unsupported'):
        detect_device('unknown')


def test_license_gate():
    config = load_config()
    config['models']['player']['download_allowed'] = False
    config['models']['player']['license_status'] = 'test_unreviewed_model'
    with pytest.raises(BaselineBlocked, match='test_unreviewed_model'):
        resolve_model(config, 'player')


def test_missing_model(tmp_path):
    config = {'models': {'test': {'download_allowed': True, 'path': str(tmp_path/'missing.pt')}}}
    with pytest.raises(BaselineBlocked, match='unavailable'):
        resolve_model(config, 'test')


def test_invalid_videos(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_video(tmp_path / 'absent.mp4')
    path = tmp_path / 'invalid.mp4'
    path.write_bytes(b'not a video')
    with pytest.raises(ValueError, match='Cannot decode'):
        validate_video(path)


def test_adapter_does_not_load_models_on_init(tmp_path):
    adapter = RoboflowAdapter(tmp_path, 'cpu')
    assert adapter.models == {}
    with pytest.raises(RuntimeError, match='prepare'):
        next(adapter.frames(tmp_path / 'absent.mp4'))


def test_cli_persists_blocker_and_creates_output(tmp_path):
    import json
    output = tmp_path/'nested'/'output'
    # Missing upstream checkout is a genuine external blocker (models are now enabled).
    code = main(['--input', str(tmp_path/'real-video-required.mp4'), '--mode',
                 'player_detection', '--device', 'cpu', '--output', str(output),
                 '--upstream', str(tmp_path/'missing-upstream')])
    report = json.loads(next(output.glob('*.json')).read_text())
    assert code == 2
    assert report['status'] == 'BLOCKED'
    assert report['frames_processed'] == 0
    assert report['frames_with_players'] is None
    assert list(output.glob('*.mp4')) == []


UPSTREAM = Path(os.environ.get('PITCHVISION_UPSTREAM', ROOT.parent/'PitchVision-References/sports'))


@pytest.mark.skipif(not (UPSTREAM/'.git').exists(), reason='pinned upstream checkout absent')
def test_pinned_upstream_is_unmodified():
    from backend.cv.adapters.roboflow_adapter import verify_upstream
    verify_upstream(UPSTREAM, load_config()['upstream']['commit'])
    with pytest.raises(BaselineBlocked, match='mismatch'):
        verify_upstream(UPSTREAM, '0' * 40)


@pytest.mark.inference
def test_real_frame_inference():
    video = os.environ.get('PITCHVISION_TEST_VIDEO')
    if not video:
        pytest.skip('BLOCKED: approved weights and PITCHVISION_TEST_VIDEO required')
    adapter = RoboflowAdapter(Path(os.environ.get('PITCHVISION_UPSTREAM', ROOT.parent/'PitchVision-References/sports')), detect_device())
    adapter.prepare('player_detection')
    metadata = validate_video(Path(video))
    frames = adapter.frames(Path(video))
    try:
        frame = next(frames)
        assert frame.shape[:2] == (metadata['height'], metadata['width'])
    finally:
        frames.close()
