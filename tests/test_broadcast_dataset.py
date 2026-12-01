"""Validation tests for prepared Main Broadcast Camera demo and challenge clips."""
import json
import pytest

from backend.cv.config import ROOT, validate_video


def test_broadcast_manifest_has_five_distinct_demo_matches():
    path = ROOT / 'datasets/manifest.json'
    assert path.is_file()
    manifest = json.loads(path.read_text(encoding='utf-8'))
    assert manifest['primary_camera'] == 'Main Broadcast Camera'
    demos = [v for v in manifest['videos'] if v['group'] == 'demo']
    assert len(demos) >= 5
    assert len({v['match_id'] for v in demos}) == len(demos)
    for entry in manifest['videos']:
        assert entry['decode_status'] == 'PASS'
        assert entry['camera_cuts'] == 0
        assert entry['encoded_resolution'] == '1920x1080'
        assert entry['fps'] == 25
        assert entry['frame_count'] == 750
        video = ROOT / entry['local_file_path']
        if video.exists():
            meta = validate_video(video)
            assert (meta['width'], meta['height']) == (1920, 1080)
            assert meta['frames'] == 750
            assert meta['fps'] == 25.0
            assert (video.parent / 'Labels-GameState.json').is_file()
            assert (video.parent / 'provenance.json').is_file()
