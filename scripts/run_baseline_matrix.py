"""Run the unchanged upstream modes over videos, one subprocess per (video, mode).

A fresh process per run keeps peak RAM/VRAM attributable to one mode and avoids the
process-global SigLIP path in sports.common.team. Persists each CLI report verbatim.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.config import MODES  # noqa: E402
from scripts.soccertrack_utils import write_json  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', nargs='+', type=Path, help='datasets/<group>/<name>/video.mp4')
    parser.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    parser.add_argument('--record', type=Path, default=ROOT / 'benchmarks/broadcast_baseline.json')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'outputs/broadcast_baseline')
    args = parser.parse_args(argv)
    env = dict(os.environ)
    env.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.ultralytics'))
    rows = {(r['clip'], r['mode']): r for r in json.loads(args.record.read_text())} if args.record.exists() else {}
    worst = 0
    for video in args.videos:
        video = video.resolve()
        clip = video.parent.name
        group = video.parent.parent.name
        directory = args.output_root / clip
        for mode in args.modes:
            report_path = directory / f'video-{mode}.json'
            if (directory / f'video-{mode}.mp4').exists() and report_path.exists() and \
                    json.loads(report_path.read_text()).get('status') == 'PASS':
                print(clip, mode, 'PASS (existing, not rerun)', flush=True)
                continue
            directory.mkdir(parents=True, exist_ok=True)
            stale = directory / f'video-{mode}.mp4'
            if stale.exists():  # partial output of an earlier non-PASS run; keep as evidence
                stale.rename(directory / f'video-{mode}.incomplete-{len(list(directory.glob("*.incomplete-*")))}.mp4')
            command = [sys.executable, '-m', 'backend.cv.pipeline.baseline', '--input', str(video),
                       '--mode', mode, '--device', 'auto', '--output', str(directory)]
            done = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
            (directory / f'{mode}.log').write_text(done.stdout + '\n--- stderr ---\n' + done.stderr[-20000:],
                                                   encoding='utf-8')
            report = json.loads(report_path.read_text()) if report_path.exists() else dict(
                status='FAIL', error=f'no report; exit {done.returncode}')
            rows[(clip, mode)] = dict(clip=clip, group=group, mode=mode.upper(),
                                      input=str(video.relative_to(ROOT)), exit_code=done.returncode,
                                      status=report['status'], error=report.get('error'),
                                      upstream_generator_executed=bool(report.get('frames_processed')),
                                      cli=report)
            write_json(args.record, sorted(rows.values(), key=lambda r: (r['clip'], r['mode'])))
            worst = max(worst, {'PASS': 0, 'BLOCKED': 2}.get(report['status'], 1))
            print(clip, mode, report['status'], done.returncode, report.get('processing_fps'), flush=True)
    return worst


if __name__ == '__main__':
    raise SystemExit(main())
