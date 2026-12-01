"""Selectively inspect official SoccerNet GSR archive members for local research."""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.soccertrack_utils import write_json

REPO = 'SoccerNet/SN-GSR-2024'
REVISION = '3cc710eb6d53a23350a3d2863311c1c0a2e645d7'
CANDIDATES = {'train.zip': ['SNGS-060', 'SNGS-077', 'SNGS-097', 'SNGS-115', 'SNGS-151', 'SNGS-170'],
              'valid.zip': ['SNGS-021', 'SNGS-040', 'SNGS-078'],
              'test.zip': ['SNGS-116', 'SNGS-135', 'SNGS-187']}
SAMPLE_FRAMES = (1, 150, 300, 450, 600, 750)


def open_archive(archive: str):
    from huggingface_hub import HfFileSystem
    return HfFileSystem().open(f'datasets/{REPO}@{REVISION}/{archive}', 'rb',
                               block_size=1024*1024, cache_type='blockcache')


def main() -> int:
    import cv2
    import numpy as np
    record = ROOT/'benchmarks/broadcast_candidates.json'
    results = json.loads(record.read_text()) if record.exists() else []
    for archive, sequences in CANDIDATES.items():
        with open_archive(archive) as stream, zipfile.ZipFile(stream) as z:
            names = set(z.namelist())
            for sequence in sequences:
                label_name = f'{sequence}/Labels-GameState.json'
                if label_name not in names:
                    continue
                destination = ROOT/'datasets/broadcast_candidates'/sequence
                destination.mkdir(parents=True, exist_ok=True)
                label_path = destination/'Labels-GameState.json'
                if not label_path.exists():
                    label_path.write_bytes(z.read(label_name))
                label = json.loads(label_path.read_text())
                images = []
                for index in SAMPLE_FRAMES:
                    member = f'{sequence}/img1/{index:06d}.jpg'
                    local = destination/f'{index:06d}.jpg'
                    if not local.exists():
                        local.write_bytes(z.read(member))
                    frame = cv2.imread(str(local))
                    if frame is None:
                        raise ValueError('Cannot decode archive sample')
                    frame = cv2.resize(frame, (640, 360))
                    cv2.putText(frame, f'{sequence} f{index} {(index-1)/25:.2f}s',
                                (10, 27), 0, .65, (0,0,255), 2)
                    images.append(frame)
                sheet = np.vstack([np.hstack(images[i:i+3]) for i in (0,3)])
                output = ROOT/'outputs/broadcast_contacts'/f'{sequence}.jpg'
                output.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(output), sheet)
                row = dict(sequence=sequence, repo=REPO, revision=REVISION, archive=archive,
                           info=label['info'], first_image=label['images'][0],
                           contact_sheet=str(output.relative_to(ROOT)), review_status='PENDING',
                           use_scope='private_noncommercial_research; no footage redistribution',
                           terms_source='https://www.soccer-net.org/faq')
                results = [item for item in results if item['sequence'] != sequence]
                results.append(row)
                write_json(ROOT/'benchmarks/broadcast_candidates.json', results)
                print(json.dumps(dict(sequence=sequence,game_id=label['info'].get('game_id'),
                                      action=label['info'].get('action_class'))),flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
