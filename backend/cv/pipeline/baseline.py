"""Headless upstream baseline entry point with honest, persisted run status."""
import argparse
import json
import logging
import os
import time
from pathlib import Path

from backend.cv.config import BaselineBlocked, MODES, ROOT, detect_device, validate_video
from backend.cv.adapters.roboflow_adapter import RoboflowAdapter


def peak_memory(device: str | None) -> dict:
    """Process peak working set (Windows) / RSS fallback and torch peak CUDA allocation."""
    import psutil
    info = psutil.Process().memory_info()
    result = dict(peak_ram_bytes=getattr(info, 'peak_wset', None) or info.rss,
                  peak_vram_bytes=None)
    if device == 'cuda':
        import torch
        # torch allocator peak only; excludes CUDA context and other processes.
        result['peak_vram_bytes'] = torch.cuda.max_memory_allocated()
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--upstream', type=Path, default=Path(os.environ.get('PITCHVISION_UPSTREAM', str(ROOT.parent / 'PitchVision-References/sports'))))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    report = dict(mode=args.mode, input=str(args.input), device=None, status='NOT TESTED',
                  video=None, frames_processed=0, frames_error=0, elapsed_seconds=None, processing_seconds=None,
                  processing_fps=None, output=None, error=None,
                  frames_with_players=None, frames_with_ball=None, unique_tracks=None,
                  frames_with_pitch_keypoints=None, frames_valid_projection=None,
                  frames_with_player_coordinates=None, peak_ram_bytes=None, peak_vram_bytes=None,
                  metric_note='Internal upstream metrics are not exposed; null means unmeasured.')
    start = time.perf_counter()
    code = 1
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        report['device'] = detect_device(args.device)
        adapter = RoboflowAdapter(args.upstream, report['device'])
        # Check prerequisites before decoding; blocked models must not trigger downloads.
        adapter.prepare(args.mode)
        report['video'] = validate_video(args.input)
        target = args.output / f'{args.input.stem}-{args.mode}.mp4'
        if target.resolve() == args.input.resolve():
            raise ValueError('Output must differ from input')
        if target.exists():
            raise FileExistsError(f'Output already exists: {target}')
        import cv2
        meta = report['video']
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'),
                                 meta['fps'], (meta['width'], meta['height']))
        if not writer.isOpened():
            raise RuntimeError(f'Video encoder failed: {target}')
        report['output'] = str(target)
        try:
            for frame in adapter.frames(args.input):
                writer.write(frame)
                report['frames_processed'] += 1
        finally:
            writer.release()
        verified = validate_video(target)
        if report['frames_processed'] != meta['frames'] or verified['frames'] != meta['frames']:
            raise RuntimeError('Input/processed/output frame counts differ')
        report['status'], code = 'PASS', 0
    except BaselineBlocked as exc:
        report.update(status='BLOCKED', error=str(exc))
        code = 2
    except Exception as exc:
        logging.exception('Baseline failed')
        report.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        # A failure may precede any frame; do not invent a failed-frame count.
        report['frames_error'] = None
    finally:
        report['elapsed_seconds'] = time.perf_counter() - start
        if report['frames_processed']:
            report['processing_seconds'] = report['elapsed_seconds']
            report['processing_fps'] = report['frames_processed'] / report['processing_seconds']
            report.update(peak_memory(report['device']))
        report['exit_code'] = code
        if args.output.is_dir():
            (args.output / f'{args.input.stem}-{args.mode}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
