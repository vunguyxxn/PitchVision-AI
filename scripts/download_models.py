"""Download only reviewed official assets; never substitute a different model."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.cv.config import ROOT, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['player', 'ball', 'pitch', 'team_features', 'all'], default='all')
    args = parser.parse_args()
    config = load_config()
    names = list(config['models']) if args.model == 'all' else [args.model]
    results = []
    for name in names:
        model = config['models'][name]
        entry = dict(model=name, source=model['source'])
        try:
            if not model['download_allowed']:
                entry.update(status='BLOCKED', reason=model['license_status'])
            elif name == 'team_features':
                from huggingface_hub import snapshot_download
                target = ROOT / model['path']
                record = target / 'pitchvision-download.json'
                if record.exists():
                    revision = json.loads(record.read_text())['revision']
                else:
                    revision = model['revision']
                snapshot_download('google/siglip-base-patch16-224', revision=revision,
                                  local_dir=target, allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', 'README.md'])
                files = {}
                for p in target.rglob('*'):
                    if p.is_file() and '.cache' not in p.parts and p != record:
                        h = hashlib.sha256()
                        with p.open('rb') as f:
                            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                                h.update(chunk)
                        files[str(p.relative_to(target))] = h.hexdigest()
                record.write_text(json.dumps(dict(revision=revision, sha256=files), indent=2))
                entry.update(status='PASS', revision=revision, files=len(files))
            else:
                import gdown
                target = ROOT / model['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    temporary = target.with_suffix('.part')
                    if not gdown.download(model['source'], str(temporary), quiet=False):
                        raise RuntimeError('Official source did not return a weight')
                    if temporary.stat().st_size < 1024:
                        raise RuntimeError('Downloaded weight too small')
                    with temporary.open('rb') as stream:
                        if stream.read(256).lstrip().lower().startswith((b'<!doctype', b'<html')):
                            raise RuntimeError('Official source returned HTML, not model bytes')
                    temporary.replace(target)
                digest = hashlib.sha256()
                with target.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        digest.update(chunk)
                record = target.with_suffix('.provenance.json')
                provenance = dict(source=model['source'], sha256=digest.hexdigest(), bytes=target.stat().st_size,
                                  upstream_commit=config['upstream']['commit'],
                                  license_status=model['license_status'], use_scope=model.get('use_scope'),
                                  redistribution_cleared=False)
                if record.exists() and json.loads(record.read_text())['sha256'] != provenance['sha256']:
                    raise RuntimeError('Local weight hash differs from recorded official download')
                record.write_text(json.dumps(provenance, indent=2))
                entry.update(status='PASS', path=str(target.relative_to(ROOT)), **provenance)
        except Exception as exc:
            entry.update(status='FAIL', reason=f'{type(exc).__name__}: {exc}')
        results.append(entry)
        print(json.dumps(entry))
    (ROOT / 'benchmarks/model_downloads.json').write_text(json.dumps(results, indent=2))
    return 1 if any(r['status'] == 'FAIL' for r in results) else 2 if any(r['status'] == 'BLOCKED' for r in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
