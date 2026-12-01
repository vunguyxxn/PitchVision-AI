"""SQLite WAL job metadata. No inference imports or background worker."""
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
from math import isfinite
from pathlib import Path
import sqlite3
from uuid import uuid4


class JobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class AnalysisJob:
    job_id: str
    status: str
    video_path: str
    output_dir: str
    progress_pct: float
    current_stage: str
    frames_processed: int
    frames_total: int | None
    created_at: str
    updated_at: str
    error_message: str | None
    frames_jsonl_path: str | None
    run_summary_path: str | None
    report_json_path: str | None
    radar_video_path: str | None
    config: dict


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class JobStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""CREATE TABLE IF NOT EXISTS analysis_jobs (
                job_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                video_path TEXT NOT NULL, output_dir TEXT NOT NULL,
                progress_pct REAL NOT NULL, current_stage TEXT NOT NULL,
                frames_processed INTEGER NOT NULL, frames_total INTEGER,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL, error_message TEXT,
                frames_jsonl_path TEXT, run_summary_path TEXT, report_json_path TEXT,
                radar_video_path TEXT, config TEXT NOT NULL)""")
            connection.commit()
        finally:
            connection.close()

    def _connect(self):
        # Autoclose is explicit in each operation; transactions use with.
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _job(row):
        if row is None:
            return None
        values = dict(row)
        values["config"] = json.loads(values["config"])
        return AnalysisJob(**values)

    def create_job(self, video_path, output_dir, config=None) -> AnalysisJob:
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be a dict")
        encoded = json.dumps(config if config is not None else {}, allow_nan=False)
        job_id, now = str(uuid4()), _now()
        connection = self._connect()
        try:
            with connection:
                connection.execute("INSERT INTO analysis_jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, "QUEUED", str(Path(video_path).resolve()), str(Path(output_dir).resolve()),
                     0., "QUEUED", 0, None, now, now, None, None, None, None, None, encoded))
        finally:
            connection.close()
        return self.get_job(job_id)

    def get_job(self, job_id) -> AnalysisJob | None:
        connection = self._connect()
        try:
            return self._job(connection.execute("SELECT * FROM analysis_jobs WHERE job_id=?", (job_id,)).fetchone())
        finally:
            connection.close()

    def list_jobs(self, limit=50) -> list[AnalysisJob]:
        _count(limit, "limit")
        connection = self._connect()
        try:
            return [self._job(row) for row in connection.execute(
                "SELECT * FROM analysis_jobs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,))]
        finally:
            connection.close()

    def _update(self, job_id, values):
        values = {**values, "updated_at": _now()}
        connection = self._connect()
        try:
            with connection:
                result = connection.execute("UPDATE analysis_jobs SET " + ",".join(key+"=?" for key in values) +
                    " WHERE job_id=?", (*values.values(), job_id))
                if result.rowcount != 1:
                    raise KeyError(job_id)
        finally:
            connection.close()
        return self.get_job(job_id)

    def update_progress(self, job_id, status, progress_pct, current_stage,
                        frames_processed=None, frames_total=None):
        status = JobStatus(status).value
        if isinstance(progress_pct, bool) or not isinstance(progress_pct, (int, float)) or not isfinite(progress_pct) or not 0 <= progress_pct <= 100:
            raise ValueError("progress_pct must be finite in [0,100]")
        if not isinstance(current_stage, str) or not current_stage:
            raise ValueError("current_stage must be nonempty")
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        processed = job.frames_processed if frames_processed is None else frames_processed
        total = job.frames_total if frames_total is None else frames_total
        _count(processed, "frames_processed")
        if total is not None:
            _count(total, "frames_total")
            if processed > total:
                raise ValueError("frames_processed exceeds frames_total")
        return self._update(job_id, dict(status=status, progress_pct=float(progress_pct),
            current_stage=current_stage, frames_processed=processed, frames_total=total,
            error_message=None if status != "FAILED" else job.error_message))

    def update_artifacts(self, job_id, **paths):
        """Attach outputs without prematurely marking a running job completed."""
        allowed = {"frames_jsonl_path", "run_summary_path", "report_json_path", "radar_video_path"}
        if not paths or not set(paths) <= allowed:
            raise ValueError("unsupported artifact field")
        return self._update(job_id, {key: None if value is None else str(Path(value).resolve()) for key, value in paths.items()})

    def mark_completed(self, job_id, frames_jsonl_path, run_summary_path=None,
                       report_json_path=None, radar_video_path=None):
        values = dict(status="COMPLETED", progress_pct=100., current_stage="COMPLETED", error_message=None,
                      frames_jsonl_path=str(Path(frames_jsonl_path).resolve()))
        for key, value in (("run_summary_path", run_summary_path), ("report_json_path", report_json_path),
                           ("radar_video_path", radar_video_path)):
            if value is not None:
                values[key] = str(Path(value).resolve())
        return self._update(job_id, values)

    def mark_failed(self, job_id, error_message, current_stage="FAILED"):
        if not isinstance(error_message, str) or not error_message:
            raise ValueError("error_message must be nonempty")
        return self._update(job_id, dict(status="FAILED", current_stage=current_stage, error_message=error_message))

    def delete_job(self, job_id: str) -> bool:
        connection = self._connect()
        try:
            with connection:
                result = connection.execute("DELETE FROM analysis_jobs WHERE job_id=?", (job_id,))
                return result.rowcount > 0
        finally:
            connection.close()

    def cleanup_incomplete_jobs(self) -> int:
        connection = self._connect()
        try:
            with connection:
                result = connection.execute("DELETE FROM analysis_jobs WHERE status IN ('QUEUED', 'RUNNING')")
                return result.rowcount
        finally:
            connection.close()
