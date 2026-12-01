"""Synchronous service boundary; CV is injected, never imported here."""
import json
from math import isfinite
from pathlib import Path
from typing import Callable
from uuid import uuid4

import cv2

from backend.visualization import (RadarConfig, build_match_report, save_match_report,
    render_radar_frame, compose_radar_overlay)
from backend.visualization.radar import ensure_h264_mp4
from backend.ai import AnalystAnswer, generate_tactical_report_markdown, answer_question
from .storage import JobStore, AnalysisJob


class PitchVisionService:
    def __init__(self, store: JobStore, workspace_dir: Path):
        self.store = store
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)

    def _job(self, job_id):
        job = self.store.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    @staticmethod
    def _file(path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def register_existing_cv_run(self, video_path: Path, frames_jsonl_path: Path,
        run_summary_path: Path | None = None, output_dir: Path | None = None) -> AnalysisJob:
        video, frames = self._file(video_path), self._file(frames_jsonl_path)
        summary = None if run_summary_path is None else self._file(run_summary_path)
        output = Path(output_dir).resolve() if output_dir is not None else self.workspace_dir / str(uuid4())
        job = self.store.create_job(video, output, config={"registered_existing_cv_run": True})
        self.store.update_artifacts(job.job_id, frames_jsonl_path=frames, run_summary_path=summary)
        return self.store.update_progress(job.job_id, "QUEUED", 0, "CV_READY")

    def generate_report_for_job(self, job_id: str) -> dict:
        job = self._job(job_id)
        if job.frames_jsonl_path is None:
            raise ValueError("job has no CV tracking artifact")
        report = build_match_report(self._file(job.frames_jsonl_path),
            None if job.run_summary_path is None else self._file(job.run_summary_path))
        path = Path(job.output_dir) / "match_report.json"
        self._protect(job, path)
        # Atomic replacement keeps an existing cached report intact on failure.
        temp = path.with_name("report-" + str(uuid4()) + ".tmp")
        try:
            save_match_report(report, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        self.store.update_artifacts(job_id, report_json_path=path)
        return report

    def get_report(self, job_id: str) -> dict:
        job = self._job(job_id)
        if job.report_json_path is not None and Path(job.report_json_path).is_file():
            return json.loads(Path(job.report_json_path).read_text(encoding="utf-8"))
        return self.generate_report_for_job(job_id)

    def get_tactical_markdown(self, job_id: str, language="vi") -> str:
        return generate_tactical_report_markdown(self.get_report(job_id), language=language)

    def ask_analyst(self, job_id: str, question: str, language="vi") -> AnalystAnswer:
        return answer_question(self.get_report(job_id), question=question, language=language)

    def _protect(self, job, output):
        protected = [job.video_path, job.frames_jsonl_path, job.run_summary_path, self.store.db_path]
        if Path(output).resolve() in {Path(p).resolve() for p in protected if p is not None}:
            raise ValueError("output cannot overwrite an input or job database")

    def export_radar_video(self, job_id: str, output_mp4_path: Path | None = None,
                           max_frames: int | None = None) -> Path:
        job = self._job(job_id)
        if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
            raise ValueError("max_frames must be a positive integer")
        if job.frames_jsonl_path is None:
            raise ValueError("job has no tracking data")
        output = Path(output_mp4_path).resolve() if output_mp4_path is not None else Path(job.output_dir) / "radar_overlay.mp4"
        self._protect(job, output)
        if job.report_json_path and output == Path(job.report_json_path).resolve():
            raise ValueError("radar output cannot overwrite cached report")
        if output.suffix.lower() != ".mp4":
            raise ValueError("radar output must have .mp4 extension")
        summary = {} if job.run_summary_path is None else json.loads(self._file(job.run_summary_path).read_text(encoding="utf-8"))
        config = RadarConfig(pitch_length_m=summary.get("pitch_length_m", 105.), pitch_width_m=summary.get("pitch_width_m", 68.))
        output.parent.mkdir(parents=True, exist_ok=True)
        temp = output.with_name("radar-" + str(uuid4()) + ".mp4")
        capture = cv2.VideoCapture(str(self._file(job.video_path)))
        writer = None
        count = 0
        try:
            if not capture.isOpened():
                raise RuntimeError("video decoder did not open")
            fps = capture.get(cv2.CAP_PROP_FPS)
            width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not isfinite(fps) or fps <= 0 or min(width, height) <= 0:
                raise ValueError("invalid video dimensions/FPS")
            writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("video encoder did not open")
            previous_id = -1
            with self._file(job.frames_jsonl_path).open(encoding="utf-8") as rows:
                for line in rows:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    frame_id = row["frame_id"]
                    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id <= previous_id:
                        raise ValueError("tracking frame IDs must strictly increase from zero or later")
                    timestamp = row["timestamp_s"]
                    if not isinstance(timestamp, (int, float)) or not isfinite(timestamp) or abs(timestamp - frame_id/fps) > .5/fps:
                        raise ValueError("tracking timestamp does not match video frame index")
                    previous_id = frame_id
                    while count <= frame_id and (max_frames is None or count < max_frames):
                        ok, image = capture.read()
                        if not ok:
                            raise RuntimeError("video ended before a requested tracking frame")
                        evidence = row if count == frame_id else {"calibration": {"valid": False}, "players": [], "ball": None}
                        writer.write(compose_radar_overlay(image, render_radar_frame(evidence, config)))
                        count += 1
                    if max_frames is not None and count >= max_frames:
                        break
            writer.release()
            writer = None
            if count == 0:
                raise ValueError("no tracking frames to export")
            # Decode the actual file, not only container metadata/claimed writes.
            verification = cv2.VideoCapture(str(temp))
            decoded = 0
            try:
                while verification.read()[0]:
                    decoded += 1
            finally:
                verification.release()
            if decoded != count:
                raise RuntimeError(f"radar decode mismatch: wrote {count}, decoded {decoded}")
            temp.replace(output)
            ensure_h264_mp4(output)
            self.store.update_artifacts(job_id, radar_video_path=output)
            return output
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            temp.unlink(missing_ok=True)

    def run_job(self, job_id: str, cv_runner: Callable[[Path, Path], dict]) -> AnalysisJob:
        job = self._job(job_id)
        if job.status != "QUEUED":
            raise ValueError("run_job requires a queued job")
        self.store.update_progress(job_id, "RUNNING", 0, "CV")
        try:
            output = Path(job.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            result = cv_runner(Path(job.video_path), output)
            if not isinstance(result, dict):
                raise ValueError("CV runner must return a dict")
            frames = self._file(result.get("frames_jsonl_path", output / "frames.jsonl"))
            summary_path = result.get("run_summary_path", output / "run_summary.json")
            if "run_summary_path" in result and summary_path is not None:
                summary_path = self._file(summary_path)
            else:
                summary_path = None if summary_path is None or not Path(summary_path).is_file() else self._file(summary_path)
            self.store.update_artifacts(job_id, frames_jsonl_path=frames, run_summary_path=summary_path)
            processed, total = result.get("frames_processed", 0), result.get("frames_expected")
            self.store.update_progress(job_id, "RUNNING", 90, "REPORT", processed, total)
            self.generate_report_for_job(job_id)
            current = self._job(job_id)
            return self.store.mark_completed(job_id, frames, summary_path, current.report_json_path, current.radar_video_path)
        except Exception as error:
            self.store.mark_failed(job_id, str(error) or type(error).__name__)
            raise
