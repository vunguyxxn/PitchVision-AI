"""Selectively download pinned MOT pairs and make frame-indexed 32-second clips."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.soccertrack_utils import (load_mot, save_mot, sha256, trim_mot,
                                      validate_source_pair, video_metadata, write_json)

REPO = 'atomscott/soccertrack-v2'
REVISION = '325bd4c57ee8e135ab652f3921d274526ada496b'
MATCHES = ('117093', '118575', '118576')
SELECTED_STARTS = {'117093': 2500, '118575': 500, '118576': 2500}


def update_manifest(results: list[dict]) -> None:
    path = ROOT/'datasets/test_videos/manifest.json'
    manifest = json.loads(path.read_text(encoding='utf-8'))
    selected_ids = {f'soccertrack-v2-{row["match_id"]}' for row in results}
    manifest['videos'] = [v for v in manifest['videos'] if v['video_id'] not in selected_ids]
    for row in results:
        match = row['match_id']
        directory = f'datasets/test_videos/soccertrack-{match}'
        if row['status'] != 'PASS':
            manifest['videos'].append(dict(video_id=f'soccertrack-v2-{match}', preparation_status='FAIL',
                                           test_status='NOT TESTED', error_type=row['error_type']))
            continue
        meta = row['output_metadata']
        manifest['videos'].append(dict(
            video_id=f'soccertrack-v2-{match}',
            source_url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{row["source_video"]}',
            match_information={'dataset_match_id': match, 'teams': None},
            dataset_release='v1.2', dataset_revision=REVISION,
            license_or_permission='CC BY 4.0; gated access accepted by user; local research',
            attribution='datasets/ATTRIBUTION.md', duration_seconds=meta['duration_seconds'],
            fps=meta['fps'], resolution=[meta['width'], meta['height']],
            camera_type='fixed panoramic full-pitch',
            local_file_path=f'{directory}/video.mp4', ground_truth_path=f'{directory}/gt.txt',
            frame_map_path=f'{directory}/frame_map.json', provenance_path=f'{directory}/provenance.json',
            source_start_frame=row['source_start_frame'], frame_count=meta['frame_count'],
            source_and_local_frame_base=0, timestamp_rule=row['timestamp_rule'],
            gt_scope=row['gt_scope'], sha256_video=row['output_video_sha256'],
            sha256_gt=row['output_gt_sha256'], preparation_status='PASS',
            test_status='NOT TESTED', roboflow_baseline_status='BLOCKED',
            known_limitations=['Strong panorama distortion; distant players/ball can be tiny',
                              'Spare stationary balls outside playing area are distractors',
                              'MOT has no ball/referee/team/pitch GT; full-match offset undocumented',
                              'Sampled visual inspection, not exhaustive ball visibility annotation']))
    manifest['prepared_video_count'] = sum(v.get('preparation_status') == 'PASS' for v in manifest['videos'])
    manifest['notes'] = ['Three distinct-match native panorama clips prepared at pinned HF release v1.2',
                         'Exact 32 seconds / 800 decoded frames each, zero-based MOT/frame map retained',
                         'All selected cameras are fixed; gently moving-camera coverage remains NOT TESTED',
                         'Original Roboflow/DFL demo rights and detection checkpoint clearance remain separate blockers']
    write_json(path, manifest)


def prepare(match: str, start: int, seconds: int, download: bool = True) -> dict:
    import cv2
    import imageio_ffmpeg
    import numpy as np
    from huggingface_hub import hf_hub_download
    raw_root = ROOT/'datasets/soccertrack_v2'
    source_name, gt_name = f'mot/clips/{match}.mp4', f'mot/{match}.txt'
    if download:
        for name in (source_name, gt_name):
            # huggingface_hub resolves stored credentials internally. Never log tokens.
            hf_hub_download(REPO, name, revision=REVISION, repo_type='dataset', local_dir=raw_root)
    source, annotations = raw_root/source_name, raw_root/gt_name
    meta = video_metadata(source)
    rows = load_mot(annotations)
    pair = validate_source_pair(meta, rows)
    if meta['fps'] != 25:
        raise ValueError('This preparation recipe requires the published 25 fps MOT clips')
    count = seconds * 25
    if start + count > meta['frame_count']:
        raise ValueError('Requested interval exceeds paired source clip')
    dest_dir = ROOT/'datasets/test_videos'/f'soccertrack-{match}'
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir/'video.mp4'
    cropped = trim_mot(rows, start, count)
    # trim uses decoded frame indexes, avoiding stream start-time and seek offsets.
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
               '-nostdin', '-y', '-i', str(source), '-an', '-vf',
               f'trim=start_frame={start}:end_frame={start+count},setpts=N/(25*TB)',
               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-r', '25',
               '-fps_mode', 'cfr', str(target)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'FFmpeg exit {result.returncode}: {result.stderr[-2000:]}')
    output_meta = video_metadata(target, decode_all=True)
    if output_meta['frame_count'] != count or output_meta['fps'] != meta['fps']:
        raise ValueError('Output frame count/FPS mismatch')
    if (output_meta['width'], output_meta['height']) != (meta['width'], meta['height']):
        raise ValueError('Native resolution changed; GT no longer in source pixel space')
    validate_source_pair(output_meta, cropped)
    save_mot(dest_dir/'gt.txt', cropped)
    mapping = [dict(clip_frame_index=i, source_clip_frame_index=start+i,
                    clip_timestamp_seconds=i/25, source_clip_timestamp_seconds=(start+i)/25)
               for i in range(count)]
    write_json(dest_dir/'frame_map.json', mapping)
    # Check visual pairing at three positions; lossy encode tolerance is measured.
    first, second = cv2.VideoCapture(str(source)), cv2.VideoCapture(str(target))
    similarities = []
    try:
        for i in (0, count//2, count-1):
            first.set(cv2.CAP_PROP_POS_FRAMES, start+i)
            second.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok_a, a = first.read(); ok_b, b = second.read()
            if not (ok_a and ok_b):
                raise ValueError('Could not decode frame-alignment sample')
            difference = float(np.abs(a.astype(np.float32)-b.astype(np.float32)).mean())
            if difference > 8:
                raise ValueError(f'Frame alignment sample has high pixel difference: {difference}')
            similarities.append(dict(clip_frame=i, source_frame=start+i, mean_absolute_pixel_difference=difference))
    finally:
        first.release(); second.release()
    artifact = dict(match_id=match, dataset=REPO, release='v1.2', revision=REVISION,
                    source_video=source_name, source_gt=gt_name,
                    source_video_sha256=sha256(source), source_gt_sha256=sha256(annotations),
                    output_video_sha256=sha256(target), output_gt_sha256=sha256(dest_dir/'gt.txt'),
                    source_metadata=meta, ground_truth=pair, output_metadata=output_meta,
                    source_start_frame=start, source_end_frame_exclusive=start+count,
                    frame_map='frame_map.json', source_and_output_frame_base=0,
                    timestamp_rule='frame_index / 25 seconds from first decoded frame; source index = start + clip index',
                    spatial_transform='identity; no crop/resize', visual_alignment_checks=similarities,
                    license='CC BY 4.0', attribution='datasets/ATTRIBUTION.md',
                    gt_scope='MOT player/goalkeeper boxes and IDs only; no ball/referee/team/pitch GT',
                    full_match_offset=None,
                    limitations=['MOT clip to full-match offset undocumented; do not attach gsr/ball/bas by assumption',
                                 'Frame correspondence verified; annotation box accuracy still requires visual review'])
    write_json(dest_dir/'provenance.json', artifact)
    return artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matches', nargs='+', choices=MATCHES, default=list(MATCHES))
    parser.add_argument('--start-frame', type=int, default=None,
                        help='Override visually selected per-match frame starts')
    parser.add_argument('--seconds', type=int, choices=range(30, 36), default=32)
    parser.add_argument('--no-download', action='store_true')
    args = parser.parse_args()
    results = []
    for match in args.matches:
        try:
            start = SELECTED_STARTS[match] if args.start_frame is None else args.start_frame
            item = prepare(match, start, args.seconds, not args.no_download)
            item['status'] = 'PASS'
        except Exception as exc:
            # Network exceptions may contain signed URLs: retain type only, never auth data.
            item = dict(match_id=match, status='FAIL', error_type=type(exc).__name__)
            if isinstance(exc, (ValueError, RuntimeError)):
                item['reason'] = str(exc)
        results.append(item)
        print(json.dumps(dict(match=match, status=item['status'])), flush=True)
    write_json(ROOT/'benchmarks/soccertrack_preparation.json', results)
    update_manifest(results)
    return 0 if all(r['status']=='PASS' for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
