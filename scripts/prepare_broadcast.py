"""Acquire only selected GSR sequence byte ranges and rebuild native 30s videos."""
import argparse
import json
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.broadcast_candidates import open_archive, REPO, REVISION
from scripts.soccertrack_utils import write_json, sha256, video_metadata


def unpack_member(blob: bytes, base: int, member: zipfile.ZipInfo) -> bytes:
    offset = member.header_offset - base
    if blob[offset:offset+4] != b'PK\x03\x04':
        raise ValueError('ZIP local header mismatch')
    name_len, extra_len = struct.unpack_from('<HH', blob, offset+26)
    start = offset + 30 + name_len + extra_len
    compressed = blob[start:start+member.compress_size]
    if member.compress_type == zipfile.ZIP_STORED:
        raw = compressed
    elif member.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(compressed, -15)
    else:
        raise ValueError('Unsupported archive compression')
    if len(raw) != member.file_size or zlib.crc32(raw) != member.CRC:
        raise ValueError('ZIP member size/CRC mismatch')
    return raw


def prepare(sequence: str, candidate: dict, stream, archive: zipfile.ZipFile) -> dict:
    import imageio_ffmpeg
    destination = ROOT/'datasets/broadcast_demo'/sequence
    destination.mkdir(parents=True, exist_ok=True)
    directory = destination/'img1'; directory.mkdir(exist_ok=True)
    names = [f'{sequence}/Labels-GameState.json'] + [f'{sequence}/img1/{i:06d}.jpg' for i in range(1,751)]
    members = [archive.getinfo(name) for name in names]
    # Sequence members are contiguous in the official archive; request only that region.
    base = min(m.header_offset for m in members)
    end = max(m.header_offset+30+len(m.filename.encode())+len(m.extra)+m.compress_size+65536 for m in members)
    compressed_total = sum(m.compress_size for m in members)
    if end-base > compressed_total*1.2:
        raise ValueError('Members are not compact; refuse broad archive download')
    missing = [m for m in members if not (destination/Path(m.filename).relative_to(sequence)).exists()]
    downloaded_bytes = 0
    if missing:
        stream.seek(base); blob = stream.read(end-base); downloaded_bytes = len(blob)
        for member in missing:
            relative = Path(member.filename).relative_to(sequence)
            target = destination/relative
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError('Unsafe archive member path')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(unpack_member(blob, base, member))
        del blob
    labels = json.loads((destination/'Labels-GameState.json').read_text())
    if len(labels['images']) != 750 or labels['info']['frame_rate'] != 25:
        raise ValueError('Unexpected source frame convention')
    target = destination/'video.mp4'
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                             '-nostdin', '-y', '-framerate', '25', '-start_number', '1',
                             '-i', str(directory/'%06d.jpg'), '-frames:v', '750', '-an',
                             '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-r', '25', str(target)],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    meta = video_metadata(target, decode_all=True)
    if meta['frame_count'] != 750 or meta['fps'] != 25 or (meta['width'],meta['height']) != (1920,1080):
        raise ValueError('Reconstructed video geometry/frame count differs from 1080p/25fps source')
    gt_images = {image['file_name']: image for image in labels['images']}
    mapping = []
    for i in range(750):
        image = gt_images[f'{i+1:06d}.jpg']
        mapping.append(dict(local_frame=i, source_jpeg=f'{i+1:06d}.jpg',
                            gsr_image_id=image['image_id'], timestamp_seconds=i/25))
    write_json(destination/'frame_map.json', mapping)
    row = dict(sequence=sequence, game_id=labels['info']['game_id'], dataset=REPO, revision=REVISION,
               dataset_version=labels['info']['version'], archive=candidate['archive'], source_info=labels['info'],
               status='PASS', video_metadata=meta, local_video=str(target.relative_to(ROOT)),
               ground_truth=str((destination/'Labels-GameState.json').relative_to(ROOT)),
               video_sha256=sha256(target), ground_truth_sha256=sha256(destination/'Labels-GameState.json'),
               acquired_byte_range=[base,end], range_bytes_read_this_run=downloaded_bytes,
               crc_verified_members=len(missing), source_member_count=751,
               scope='private_noncommercial_research_only; no public footage redistribution',
               source_url=f'https://huggingface.co/datasets/{REPO}/blob/{REVISION}/{candidate["archive"]}',
               frame_rule='local i maps to source JPEG i+1 and associated GSR image_id; t=i/25',
               modifications='JPEG sequence reconstructed as H264 CRF18, no resize/crop/interpolation/audio')
    write_json(destination/'provenance.json', row)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequences', nargs='+', required=True)
    args = parser.parse_args()
    candidates = {r['sequence']:r for r in json.loads((ROOT/'benchmarks/broadcast_candidates.json').read_text())}
    record = ROOT/'benchmarks/broadcast_preparation.json'
    results = json.loads(record.read_text()) if record.exists() else []
    by_archive = {}
    for sequence in args.sequences:
        by_archive.setdefault(candidates[sequence]['archive'], []).append(sequence)
    for archive_name, sequences in by_archive.items():
        with open_archive(archive_name) as stream, zipfile.ZipFile(stream) as archive:
            for sequence in sequences:
                try:
                    row = prepare(sequence, candidates[sequence], stream, archive)
                except Exception as exc:
                    row = dict(sequence=sequence,status='FAIL',error_type=type(exc).__name__)
                    if isinstance(exc,(ValueError,RuntimeError)):
                        row['reason']=str(exc)
                results = [r for r in results if r['sequence']!=sequence]+[row]
                write_json(record, results)
                print(sequence,row['status'],flush=True)
    return 0 if all(r['status']=='PASS' for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
