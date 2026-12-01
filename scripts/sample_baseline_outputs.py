"""Extract 6-frame contact sheets from baseline output videos for visual inspection."""
import argparse
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_INDICES = (0, 149, 299, 449, 599, 749)


def make_sheet(video: Path, output: Path, title: str) -> bool:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    picks = [min(i, max(total - 1, 0)) for i in SAMPLE_INDICES]
    tiles = []
    for idx in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return False
        tile = cv2.resize(frame, (640, 360))
        cv2.putText(tile, f'{title} f{idx + 1} {idx / fps:.2f}s', (10, 27), 0, .65, (0, 255, 255), 2)
        tiles.append(tile)
    cap.release()
    sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', nargs='+', type=Path)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/baseline_reviews')
    args = parser.parse_args(argv)
    ok_all = True
    for video in args.videos:
        clip = video.parent.name
        out = args.out_dir / f'{clip}-{video.stem}.jpg'
        ok = make_sheet(video, out, f'{clip} {video.stem}')
        print(f'{clip}/{video.name}: {"OK" if ok else "FAIL"} -> {out.relative_to(ROOT)}', flush=True)
        ok_all = ok_all and ok
    return 0 if ok_all else 1


if __name__ == '__main__':
    raise SystemExit(main())
