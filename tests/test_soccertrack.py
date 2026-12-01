"""Dataset contracts; integration cases use downloaded real SoccerTrack footage."""
from pathlib import Path
import json

import numpy as np
import pytest

from backend.cv.config import ROOT
from scripts.soccertrack_utils import (load_mot, trim_mot, validate_source_pair,
                                      video_metadata, sha256)


@pytest.mark.parametrize('match', ['117093', '118575', '118576'])
def test_real_prepared_clip_and_gt(match):
    directory = ROOT/'datasets/test_videos'/f'soccertrack-{match}'
    provenance = directory/'provenance.json'
    if not provenance.exists():
        pytest.skip('Real prepared SoccerTrack pair unavailable')
    info = json.loads(provenance.read_text())
    manifest = json.loads((ROOT/'datasets/test_videos/manifest.json').read_text())
    entry = next(v for v in manifest['videos'] if v['video_id'] == f'soccertrack-v2-{match}')
    assert entry['preparation_status'] == 'PASS'
    assert (ROOT/entry['local_file_path']).resolve() == (directory/'video.mp4').resolve()
    assert entry['dataset_revision'] == info['revision']
    assert entry['sha256_gt'] == info['output_gt_sha256']
    meta = video_metadata(directory/'video.mp4', decode_all=True)
    rows = load_mot(directory/'gt.txt')
    pair = validate_source_pair(meta, rows)
    assert meta['frame_count'] == 800
    assert meta['decoded_frames'] == 800
    assert meta['fps'] == 25
    assert meta['duration_seconds'] == 32
    assert (meta['width'], meta['height']) == (4096, 1080)
    assert pair['rows'] == 17600
    assert pair['unique_ids'] == 22
    assert sha256(directory/'gt.txt') == info['output_gt_sha256']
    mapping = json.loads((directory/'frame_map.json').read_text())
    start = info['source_start_frame']
    assert len(mapping) == 800
    for i, entry in enumerate(mapping):
        assert entry['clip_frame_index'] == i
        assert entry['source_clip_frame_index'] == start+i
        assert entry['clip_timestamp_seconds'] == i/25
        assert entry['source_clip_timestamp_seconds'] == (start+i)/25
    raw = load_mot(ROOT/'datasets/soccertrack_v2'/info['source_gt'])
    assert np.array_equal(rows, trim_mot(raw, start, 800))


def test_missing_actual_gt_frame_is_rejected():
    """Remove a real annotation frame in memory; no synthetic detections."""
    path = ROOT/'datasets/soccertrack_v2/mot/117093.txt'
    if not path.exists():
        pytest.skip('Actual MOT data unavailable')
    rows = load_mot(path)
    incomplete = rows[rows[:, 0] != 510]
    with pytest.raises(ValueError, match='missing'):
        trim_mot(incomplete, 500, 800)


def test_source_alignment_offset_is_rejected():
    path = ROOT/'datasets/soccertrack_v2/mot/117093.txt'
    if not path.exists():
        pytest.skip('Actual MOT data unavailable')
    rows = load_mot(path)
    video = {'frame_count': int(rows[:, 0].max()) + 2}
    with pytest.raises(ValueError, match='coverage'):
        validate_source_pair(video, rows)
