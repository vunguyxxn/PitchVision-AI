"""Run six CLI preflights and record original-baseline blockers separately."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.config import MODES


def main():
    rows = []
    for mode in MODES:
        command = [sys.executable, '-m', 'backend.cv.pipeline.baseline', '--input',
                   'datasets/test_videos/2e57b9_0.mp4', '--mode', mode,
                   '--device', 'auto', '--output', 'outputs/preflight']
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        logfile = ROOT/'outputs'/f'preflight-{mode}.log'
        logfile.write_text(result.stdout + result.stderr, encoding='utf-8')
        reportfile = ROOT/'outputs/preflight'/f'2e57b9_0-{mode}.json'
        report = json.loads(reportfile.read_text()) if reportfile.exists() else {}
        rows.append(dict(mode=mode.upper(), input_video='2e57b9_0', resolution=None,
                         fps=None, duration_seconds=None, device=report.get('device'),
                         original_baseline_status='BLOCKED', original_exit_code=None,
                         original_processing_seconds=None, output_file=None,
                         reason='Checkpoint terms unresolved; demo video rights unresolved; no approved assets',
                         warnings=['Infrastructure tests are not inference tests'],
                         cli_command=command, cli_exit_code=result.returncode,
                         cli_preflight=report))
        print(mode, result.returncode, report.get('status'), flush=True)
    payload = dict(phase='01', status='INCOMPLETE', date='2026-11-30',
                   inference_executed=False, rows=rows,
                   metrics={name: None for name in ['input_frames', 'successful_frames', 'error_frames',
                     'frames_with_players', 'frames_with_ball', 'tracks_created',
                     'frames_with_pitch_keypoints', 'frames_valid_projection',
                     'frames_with_player_coordinates', 'processing_fps', 'processing_seconds',
                     'peak_ram_bytes', 'peak_vram_bytes']},
                   note='Null means unmeasured. No ground truth; no mAP/HOTA/IDF1/coordinate accuracy.')
    (ROOT/'benchmarks/phase01_baseline.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return 0 if all(r['cli_exit_code'] == 2 and r['cli_preflight'].get('status') == 'BLOCKED' for r in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
