"""Build 30 s Main Broadcast Camera clips from official SoccerNet GSR 2024 archives.

Two separate steps so only the network step needs network access:
  fetch  - read the 750 img1 JPEGs of each selected sequence from the official
           archive via HTTP range requests (no full split download).
  build  - local only: shot-cut screening, H.264 encode at the native 25 fps,
           full-decode verification, contact sheet, provenance.

No pixels are altered besides the lossy encode; frame N (1-based) -> t=(N-1)/25 s.
Footage is private noncommercial research only (https://www.soccer-net.org/faq).
"""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.soccertrack_utils import sha256, write_json  # noqa: E402

REPO = 'SoccerNet/SN-GSR-2024'
REVISION = '3cc710eb6d53a23350a3d2863311c1c0a2e645d7'
FRAMES = 750
FPS = 25
CANDIDATES = ROOT / 'datasets/broadcast_candidates'
RECORD = ROOT / 'benchmarks/broadcast_clips.json'
# Hard-cut screening thresholds on consecutive 160x90 frames. A frame pair is
# flagged when BOTH the HSV histogram Bhattacharyya distance and the mean
# absolute grey difference exceed these values; flagged pairs require visual review.
CUT_HIST = 0.35
CUT_GREY = 30.0


def archive_of(sequence: str) -> str:
    rows = json.loads((ROOT / 'benchmarks/broadcast_candidates.json').read_text())
    for row in rows:
        if row['sequence'] == sequence:
            return row['archive']
    raise KeyError(f'{sequence} is not a reviewed candidate')


def fetch(sequences: list[str]) -> None:
    from huggingface_hub import HfFileSystem
    by_archive: dict[str, list[str]] = {}
    for sequence in sequences:
        by_archive.setdefault(archive_of(sequence), []).append(sequence)
    for archive, items in by_archive.items():
        path = f'datasets/{REPO}@{REVISION}/{archive}'
        with HfFileSystem().open(path, 'rb', block_size=4 * 1024 * 1024,
                                 cache_type='blockcache') as stream, zipfile.ZipFile(stream) as z:
            for sequence in items:
                target = CANDIDATES / sequence / 'img1'
                target.mkdir(parents=True, exist_ok=True)
                for index in range(1, FRAMES + 1):
                    local = target / f'{index:06d}.jpg'
                    if not local.exists():
                        local.write_bytes(z.read(f'{sequence}/img1/{index:06d}.jpg'))
                print(json.dumps(dict(sequence=sequence, archive=archive, frames=FRAMES)), flush=True)


def screen_cuts(img_dir: Path) -> dict:
    import cv2
    import numpy as np
    previous = None
    scores = []
    for index in range(1, FRAMES + 1):
        frame = cv2.imread(str(img_dir / f'{index:06d}.jpg'))
        if frame is None:
            raise ValueError(f'Cannot decode {img_dir / f"{index:06d}.jpg"}')
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if previous is not None:
            h = float(cv2.compareHist(previous[0], hist, cv2.HISTCMP_BHATTACHARYYA))
            g = float(np.abs(previous[1] - grey).mean())
            scores.append((index, h, g))
        previous = (hist, grey)
    flagged = [dict(frame=i, hist=round(h, 4), grey=round(g, 2))
               for i, h, g in scores if h > CUT_HIST and g > CUT_GREY]
    top = sorted(scores, key=lambda s: s[1], reverse=True)[:5]
    return dict(thresholds=dict(hist=CUT_HIST, grey=CUT_GREY), flagged=flagged,
                max_hist=round(max(s[1] for s in scores), 4),
                max_grey=round(max(s[2] for s in scores), 2),
                top_hist=[dict(frame=i, hist=round(h, 4), grey=round(g, 2)) for i, h, g in top])


def contact_sheet(img_dir: Path, output: Path, sequence: str) -> None:
    import cv2
    import numpy as np
    picks = np.linspace(1, FRAMES, 12).round().astype(int)
    tiles = []
    for index in picks:
        tile = cv2.resize(cv2.imread(str(img_dir / f'{index:06d}.jpg')), (480, 270))
        cv2.putText(tile, f'{sequence} f{index} {(index - 1) / FPS:.2f}s', (8, 24), 0, .6, (0, 0, 255), 2)
        tiles.append(tile)
    sheet = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(3)])
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def build(assignments: dict[str, str]) -> int:
    import imageio_ffmpeg
    from backend.cv.config import validate_video
    import cv2
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    records = {r['sequence']: r for r in json.loads(RECORD.read_text())} if RECORD.exists() else {}
    failures = 0
    for sequence, group in assignments.items():
        source = CANDIDATES / sequence
        img_dir = source / 'img1'
        missing = [i for i in range(1, FRAMES + 1) if not (img_dir / f'{i:06d}.jpg').exists()]
        if missing:
            raise FileNotFoundError(f'{sequence}: {len(missing)} frames missing; run fetch first')
        destination = ROOT / 'datasets' / group / sequence
        destination.mkdir(parents=True, exist_ok=True)
        video = destination / 'video.mp4'
        if not video.exists():
            subprocess.run([ffmpeg, '-hide_banner', '-loglevel', 'error', '-framerate', str(FPS),
                            '-start_number', '1', '-i', str(img_dir / '%06d.jpg'), '-frames:v', str(FRAMES),
                            '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-pix_fmt', 'yuv420p',
                            '-r', str(FPS), str(video)], check=True)
        shutil.copyfile(source / 'Labels-GameState.json', destination / 'Labels-GameState.json')
        capture = cv2.VideoCapture(str(video))
        decoded = 0
        while capture.grab():
            decoded += 1
        capture.release()
        meta = validate_video(video)
        label = json.loads((source / 'Labels-GameState.json').read_text())
        cuts = screen_cuts(img_dir)
        sheet = ROOT / 'outputs/broadcast_contacts' / f'{sequence}-full.jpg'
        contact_sheet(img_dir, sheet, sequence)
        ok = decoded == FRAMES == meta['frames'] and (meta['width'], meta['height']) == (1920, 1080)
        failures += not ok
        record = dict(sequence=sequence, group=group, repo=REPO, revision=REVISION,
                      archive=archive_of(sequence), info=label['info'],
                      video=str(video.relative_to(ROOT)), video_sha256=sha256(video),
                      labels_sha256=sha256(destination / 'Labels-GameState.json'),
                      width=meta['width'], height=meta['height'], fps=meta['fps'],
                      container_frames=meta['frames'], decoded_frames=decoded,
                      duration_seconds=decoded / FPS,
                      encode='libx264 crf16 preset slow yuv420p, 25 fps CFR from original JPEGs',
                      frame_map='frame N (1-based GSR image) == decoded index N-1, t=(N-1)/25 s',
                      cut_screening=cuts, contact_sheet=str(sheet.relative_to(ROOT)),
                      decode_check='PASS' if ok else 'FAIL',
                      use_scope='private_noncommercial_research; no footage redistribution or public demo',
                      terms_source='https://www.soccer-net.org/faq')
        write_json(destination / 'provenance.json', record)
        records[sequence] = record
        write_json(RECORD, sorted(records.values(), key=lambda r: r['sequence']))
        print(json.dumps(dict(sequence=sequence, group=group, decode=record['decode_check'],
                              flagged_cuts=len(cuts['flagged']), max_hist=cuts['max_hist'])), flush=True)
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['fetch', 'build'])
    parser.add_argument('items', nargs='+', help='fetch: SNGS-xxx; build: SNGS-xxx=group')
    args = parser.parse_args(argv)
    if args.step == 'fetch':
        fetch(args.items)
        return 0
    assignments = dict(item.split('=', 1) for item in args.items)
    if not set(assignments.values()) <= {'demo', 'challenge', 'benchmark'}:
        raise ValueError('group must be demo, challenge or benchmark')
    return build(assignments)


if __name__ == '__main__':
    raise SystemExit(main())
