"""Record real-dataset CLI attempts distinctly from inference and GT-crop checks."""
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.config import MODES
from backend.cv.pipeline.baseline import main as baseline
from scripts.prepare_soccertrack import MATCHES
from scripts.soccertrack_utils import write_json


def main() -> int:
    rows = []
    for match in MATCHES:
        source = ROOT/'datasets/test_videos'/f'soccertrack-{match}'/'video.mp4'
        provenance = json.loads((source.parent/'provenance.json').read_text())
        for mode in MODES:
            directory = ROOT/'outputs/soccertrack_baseline'/match
            args = ['--input', str(source), '--mode', mode, '--device', 'auto', '--output', str(directory)]
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                code = baseline(args)
            (directory/f'{mode}.log').write_text(console.getvalue(), encoding='utf-8')
            report = json.loads((directory/f'video-{mode}.json').read_text())
            row = dict(match_id=match, mode=mode.upper(),
                       input=str(source.relative_to(ROOT)), input_metadata=provenance['output_metadata'],
                       dataset_revision=provenance['revision'], device=report['device'],
                       status=report['status'], exit_code=code, error=report['error'],
                       processing_seconds=report['processing_seconds'], output_file=report['output'],
                       frames_processed=report['frames_processed'], cli=report,
                       original_upstream_generator_executed=bool(report['frames_processed']))
            rows.append(row)
            print(match, mode, report['status'], code, flush=True)
    write_json(ROOT/'benchmarks/soccertrack_baseline_attempts.json', rows)
    path = ROOT/'benchmarks/phase01_baseline.json'
    payload = json.loads(path.read_text())
    payload['dataset_attempts'] = rows
    payload['prepared_dataset_frames'] = 2400
    payload['dataset_revision'] = '325bd4c57ee8e135ab652f3921d274526ada496b'
    payload['separate_real_team_component_check'] = 'benchmarks/team_features_real.json'
    payload['note'] = 'Prepared input has 2400 frames, but no original detector pipeline frames were inferred. GT-box TeamClassifier diagnostic is separate. Null CV metrics remain unmeasured.'
    write_json(path, payload)
    return 1 if any(row['status']=='FAIL' for row in rows) else 2 if any(row['status']=='BLOCKED' for row in rows) else 0


if __name__ == '__main__':
    raise SystemExit(main())
