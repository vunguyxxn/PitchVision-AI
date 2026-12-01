"""MOT clip indexing and frame-preserving preparation helpers (no inference)."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_mot(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, delimiter=',', ndmin=2)
    if rows.shape[1] != 10 or not np.isfinite(rows).all():
        raise ValueError('Expected finite ten-column MOT annotations')
    if (rows[:, :2] != np.floor(rows[:, :2])).any():
        raise ValueError('MOT frames and identities must be integer-valued')
    if (rows[:, 0] < 0).any() or (rows[:, 4:6] <= 0).any():
        raise ValueError('Negative frame or nonpositive box size')
    if len(np.unique(rows[:, :2], axis=0)) != len(rows):
        raise ValueError('Duplicate frame/identity pair')
    return rows


def trim_mot(rows: np.ndarray, start: int, count: int) -> np.ndarray:
    if start < 0 or count <= 0:
        raise ValueError('Invalid frame range')
    subset = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + count)].copy()
    subset[:, 0] -= start
    if not np.array_equal(np.unique(subset[:, 0]), np.arange(count)):
        raise ValueError('Ground truth missing one or more requested frames')
    return subset


def video_metadata(path: Path, decode_all: bool = False) -> dict:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError('Cannot open video')
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = (int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or min(count, width, height) <= 0:
            raise ValueError('Invalid video metadata')
        decoded = 0
        if decode_all:
            while capture.grab():
                decoded += 1
            if decoded != count:
                raise ValueError(f'Decoded {decoded} frames, container advertises {count}')
        return dict(fps=fps, frame_count=count, width=width, height=height,
                    duration_seconds=count/fps, decoded_frames=decoded if decode_all else None)
    finally:
        capture.release()


def validate_source_pair(video: dict, rows: np.ndarray) -> dict:
    frames = np.unique(rows[:, 0]).astype(int)
    if not np.array_equal(frames, np.arange(video['frame_count'])):
        raise ValueError('Source GT frame coverage differs from paired clip')
    counts = np.unique(rows[:, 0], return_counts=True)[1]
    return dict(frame_base=0, unique_ids=int(len(np.unique(rows[:, 1]))),
                annotated_frames=len(frames), rows=len(rows),
                boxes_per_frame_min=int(counts.min()), boxes_per_frame_max=int(counts.max()))


def save_mot(path: Path, rows: np.ndarray):
    np.savetxt(path, rows, delimiter=',', fmt=['%d', '%d'] + ['%.2f'] * 4 + ['%d'] * 4)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
