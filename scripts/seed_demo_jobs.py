"""Idempotently register the 5 completed PnLCalib match runs and generate match_report.json."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.service import PitchVisionService
from backend.app.storage import AnalysisJob, JobStore

DEMO_CLIPS: list[tuple[str, str]] = [
    ("SNGS-060", "datasets/demo/SNGS-060/video.mp4"),
    ("SNGS-097", "datasets/demo/SNGS-097/video.mp4"),
    ("SNGS-078", "datasets/demo/SNGS-078/video.mp4"),
    ("SNGS-187", "datasets/demo/SNGS-187/video.mp4"),
    ("SNGS-040", "datasets/challenge/SNGS-040/video.mp4"),
]


def seed_demo_jobs(
    db_path: Path = ROOT / "outputs" / "app_workspace" / "pitchvision.db",
    workspace_dir: Path = ROOT / "outputs" / "app_workspace",
    pnlcalib_root: Path = ROOT / "outputs" / "unified_p04_pnlcalib",
) -> list[AnalysisJob]:
    store = JobStore(db_path)
    service = PitchVisionService(store=store, workspace_dir=workspace_dir)
    existing_by_frames = {
        str(Path(job.frames_jsonl_path).resolve()): job
        for job in store.list_jobs(limit=500)
        if job.frames_jsonl_path is not None
    }

    seeded_jobs: list[AnalysisJob] = []
    for clip_id, rel_video in DEMO_CLIPS:
        video_path = (ROOT / rel_video).resolve()
        frames_jsonl = (pnlcalib_root / clip_id / "frames.jsonl").resolve()
        run_summary = (pnlcalib_root / clip_id / "run_summary.json").resolve()
        job_output_dir = (workspace_dir / "demo_jobs" / clip_id).resolve()

        existing = existing_by_frames.get(str(frames_jsonl))
        if existing is not None:
            report = service.get_report(existing.job_id)
            if existing.status != "COMPLETED":
                summary_data = json.loads(run_summary.read_text(encoding="utf-8"))
                frames_processed = summary_data.get("frames_processed", 0)
                frames_total = summary_data.get("frames_total")
                store.update_progress(
                    existing.job_id,
                    "RUNNING",
                    90.0,
                    "REPORT",
                    frames_processed=frames_processed,
                    frames_total=frames_total,
                )
                existing = store.mark_completed(
                    existing.job_id,
                    frames_jsonl,
                    run_summary,
                    Path(existing.output_dir) / "match_report.json",
                    existing.radar_video_path,
                )
            print(
                f"[SKIP] {clip_id}: job_id={existing.job_id}, "
                f"players={len(report['players'])}, events={len(report['events'])}"
            )
            seeded_jobs.append(existing)
            continue

        job = service.register_existing_cv_run(
            video_path=video_path,
            frames_jsonl_path=frames_jsonl,
            run_summary_path=run_summary,
            output_dir=job_output_dir,
        )
        summary_data = json.loads(run_summary.read_text(encoding="utf-8"))
        frames_processed = summary_data.get("frames_processed", 0)
        frames_total = summary_data.get("frames_total")
        store.update_progress(
            job.job_id,
            "RUNNING",
            90.0,
            "REPORT",
            frames_processed=frames_processed,
            frames_total=frames_total,
        )
        report = service.generate_report_for_job(job.job_id)
        completed = store.mark_completed(
            job.job_id,
            frames_jsonl,
            run_summary,
            job_output_dir / "match_report.json",
        )
        print(
            f"[SEED] {clip_id}: job_id={completed.job_id}, "
            f"frames={completed.frames_processed}/{completed.frames_total}, "
            f"players={len(report['players'])}, events={len(report['events'])}"
        )
        seeded_jobs.append(completed)

    return seeded_jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed 5 completed PnLCalib match jobs into PitchVision DB.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=ROOT / "outputs" / "app_workspace" / "pitchvision.db",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=ROOT / "outputs" / "app_workspace",
    )
    parser.add_argument(
        "--pnlcalib-root",
        type=Path,
        default=ROOT / "outputs" / "unified_p04_pnlcalib",
    )
    args = parser.parse_args()
    seed_demo_jobs(
        db_path=args.db_path,
        workspace_dir=args.workspace_dir,
        pnlcalib_root=args.pnlcalib_root,
    )


if __name__ == "__main__":
    main()
