"""CPU product demo from existing tracking JSONL; never runs CV inference."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import JobStore, PitchVisionService


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_role_segments(frames_jsonl: Path, output_dir: Path) -> tuple[Path, dict]:
    """Thin input adapter for the loader's immutable-role track invariant.

    Never relabel a detection or merge identities: split only at role changes,
    retaining reversible source-track/frame bounds for each analysis segment.
    """
    highest = -1
    with frames_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                for player in json.loads(line).get("players", []):
                    tid = player.get("track_id")
                    if tid is not None:
                        highest = max(highest, tid)
    segments, current = [], {}
    changes = 0
    derived = output_dir / "frames_role_segments.jsonl"
    # Write only the demo's derived output, never modify the source JSONL.
    with frames_jsonl.open(encoding="utf-8") as source, derived.open("w", encoding="utf-8") as dest:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            for player in row.get("players", []):
                tid = player.get("track_id")
                if tid is None:
                    continue
                role = player["role"]
                previous = current.get(tid)
                if previous is None or previous["role"] != role:
                    analysis_id = tid
                    if previous is not None:
                        highest += 1
                        analysis_id = highest
                        changes += 1
                    previous = dict(analysis_track_id=analysis_id, source_track_id=tid, role=role,
                        start_frame=row["frame_id"], end_frame=row["frame_id"], sample_count=0)
                    current[tid] = previous
                    segments.append(previous)
                previous["end_frame"] = row["frame_id"]
                previous["sample_count"] += 1
                player["track_id"] = previous["analysis_track_id"]
            dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
    info = dict(role_change_count=changes, segments=segments,
        note="Analysis track segments split at source role changes. IDs are reversible technical IDs, not real identities; workload/events are segment-conditional, not whole source-track totals.")
    if changes == 0:
        derived.unlink()
        return frames_jsonl, info
    (output_dir / "track_role_mapping.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    return derived, info


def make_contact_sheet(video_path: Path, image_path: Path) -> dict:
    """Decode-count output then sample six actual indices, labeling video times.

    Very short videos may repeat sampled indices, explicitly labeled as such.
    This is QA of the exported radar video, not extra source/model processing.
    """
    capture = cv2.VideoCapture(str(video_path))
    count = 0
    try:
        if not capture.isOpened():
            raise RuntimeError("cannot decode radar video")
        fps = capture.get(cv2.CAP_PROP_FPS)
        while capture.read()[0]:
            count += 1
    finally:
        capture.release()
    if count == 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("radar video has no frames or invalid FPS")
    indices = np.linspace(0, count-1, 6).round().astype(int).tolist()
    wanted = set(indices)
    tiles = {}
    capture = cv2.VideoCapture(str(video_path))
    try:
        for frame_id in range(count):
            ok, image = capture.read()
            if not ok:
                raise RuntimeError("radar decode changed during contact sampling")
            if frame_id in wanted:
                tile = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
                label = np.zeros((26, 640, 3), dtype=np.uint8)
                cv2.putText(label, f"frame {frame_id} | {frame_id/fps:.2f} s", (10, 18),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA)
                tiles[frame_id] = np.vstack((label, tile))
    finally:
        capture.release()
    sheet = np.vstack([np.hstack([tiles[i] for i in indices[start:start+3]]) for start in (0, 3)])
    if not cv2.imwrite(str(image_path), sheet):
        raise RuntimeError("contact sheet encoder failed")
    return dict(decoded_frames=count, fps=fps, sampled_frame_ids=indices,
                sampled_timestamps_s=[i/fps for i in indices], image_shape=list(sheet.shape))


def generate_demo(video: Path, frames_jsonl: Path, output_dir: Path,
                  run_summary: Path | None = None, db: Path | None = None,
                  max_frames: int | None = None, skip_video: bool = False) -> dict:
    if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be positive")
    video, frames_jsonl, output_dir = Path(video).resolve(), Path(frames_jsonl).resolve(), Path(output_dir).resolve()
    run_summary = None if run_summary is None else Path(run_summary).resolve()
    inputs = [video, frames_jsonl] + ([] if run_summary is None else [run_summary])
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Output directories may not contain a read-only source artifact.
    if any(path.is_relative_to(output_dir) for path in inputs):
        raise ValueError("demo output directory must be separate from source inputs")
    database = Path(db).resolve() if db is not None else output_dir / "pitchvision.db"
    if database in inputs:
        raise ValueError("database cannot overwrite a source input")
    names = ["match_report.json", "tactical_report_vi.md", "tactical_report_en.md", "qa_samples.json",
             "demo_summary.json", "radar_overlay.mp4", "radar_contact.jpg", "frames_role_segments.jsonl",
             "track_role_mapping.json"]
    if database in [output_dir/name for name in names]:
        raise ValueError("database collides with a demo output")
    hashes = {str(path): _hash(path) for path in inputs}
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    store = JobStore(database)
    service = PitchVisionService(store, output_dir)
    analysis_frames, role_mapping = prepare_role_segments(frames_jsonl, output_dir)
    job = service.register_existing_cv_run(video, analysis_frames, run_summary, output_dir)
    try:
        store.update_progress(job.job_id, "RUNNING", 0, "REPORT")
        report = service.generate_report_for_job(job.job_id)
        if role_mapping["role_change_count"]:
            # Attach provenance to the cached report; all analytics still come
            # from the existing service, without copying/replacing algorithms.
            report["summary_meta"]["source_jsonl_original"] = str(frames_jsonl)
            report["summary_meta"]["track_role_mapping"] = role_mapping
            report["honesty_notes"].append(role_mapping["note"])
            from backend.visualization import save_match_report
            save_match_report(report, output_dir / "match_report.json")
        for language in ("vi", "en"):
            (output_dir / f"tactical_report_{language}.md").write_text(
                service.get_tactical_markdown(job.job_id, language), encoding="utf-8")
        questions = [("Kiểm soát bóng trong cửa sổ quan sát?", True),
                     ("Quãng đường chạy và sprint của các track quan sát?", True), ("xG của đội 0?", False)]
        qa = []
        for question, expected in questions:
            answer = service.ask_analyst(job.job_id, question)
            qa.append(dict(question=question, expected_supported=expected, answer=asdict(answer),
                           expectation_met=answer.supported == expected))
        if qa[-1]["answer"]["supported"] or not qa[-1]["answer"]["refusal_reason"]:
            raise RuntimeError("unsupported xG question was not refused")
        (output_dir / "qa_samples.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        store.update_progress(job.job_id, "RUNNING", 50, "RADAR")
        radar = None
        contact = None
        if not skip_video:
            radar = service.export_radar_video(job.job_id, max_frames=max_frames)
            contact = make_contact_sheet(radar, output_dir / "radar_contact.jpg")
        after = {str(path): _hash(path) for path in inputs}
        if after != hashes:
            raise RuntimeError("a source input changed during demo generation")
        processed = report["summary_meta"]["frame_count"]
        store.update_progress(job.job_id, "RUNNING", 99, "VERIFY", processed, processed)
        job = store.mark_completed(job.job_id, analysis_frames, run_summary,
                                   output_dir / "match_report.json", radar)
        result = dict(job_id=job.job_id, status=job.status, device="cpu", inference_executed=False,
            elapsed_seconds=round(time.perf_counter()-started, 3),
            source_hashes_before=hashes, source_hashes_after=after,
            report_frames=processed, video_max_frames=max_frames, video_skipped=skip_video,
            source_jsonl_original=str(frames_jsonl), analysis_jsonl=str(analysis_frames),
            role_change_count=role_mapping["role_change_count"],
            radar_verification=contact, qa_expectations_met=all(item["expectation_met"] for item in qa),
            outputs=dict(database=str(database), match_report=str(output_dir/"match_report.json"),
                tactical_vi=str(output_dir/"tactical_report_vi.md"), tactical_en=str(output_dir/"tactical_report_en.md"),
                qa_samples=str(output_dir/"qa_samples.json"), radar_video=None if radar is None else str(radar),
                radar_contact=None if contact is None else str(output_dir/"radar_contact.jpg")),
            key_metrics=dict(possession=report["possession"], player_tracks=len(report["players"]),
                             candidate_events=len(report["events"])),
            notes=["No CV inference was executed; inputs reused read-only.",
                   "max_frames limits radar video only; report and Q&A cover the full supplied JSONL.",
                   "Missing supported-query evidence is reported honestly, not fabricated to satisfy a demo check.",
                   "Reports inherit calibration/visibility/EMA limits; candidate events are not verified actions."])
        (output_dir / "demo_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        return result
    except Exception as error:
        store.mark_failed(job.job_id, str(error) or type(error).__name__)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--frames-jsonl", required=True, type=Path)
    parser.add_argument("--run-summary", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    result = generate_demo(args.video, args.frames_jsonl, args.output_dir, args.run_summary,
                           args.db, args.max_frames, args.skip_video)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
