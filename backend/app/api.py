"""Thin FastAPI wrapper delegating persistence, reports, radar export, and Q&A to PitchVisionService."""
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from typing import Callable, Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
import cv2
from pydantic import BaseModel, Field

from backend.visualization.radar import ensure_h264_mp4
from .service import PitchVisionService
from .storage import JobStore

ALLOWED_CORS_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    language: Literal["vi", "en"] = "vi"


def _run_default_cv_subprocess(
    video_path: Path,
    output_dir: Path,
    set_proc: Callable[[subprocess.Popen | None], None],
    cancel_event: threading.Event,
) -> dict:
    env = os.environ.copy()
    env.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[2] / ".ultralytics"))
    cmd = [
        sys.executable,
        "-m",
        "backend.cv.pipeline.unified",
        "--input",
        str(video_path),
        "--output",
        str(output_dir),
        "--device",
        "auto",
        "--engine",
        "upgraded",
        "--calibrator",
        "pnlcalib",
        "--calib-stride",
        "2",
        "--half",
    ]
    proc = subprocess.Popen(cmd, env=env)
    set_proc(proc)
    try:
        rc = proc.wait()
        if cancel_event.is_set():
            raise RuntimeError("Upload cancelled by newer request")
        if rc != 0:
            raise RuntimeError(f"CV pipeline exited with code {rc}")
    finally:
        set_proc(None)

    summary_path = output_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    return {
        "frames_jsonl_path": output_dir / "frames.jsonl",
        "run_summary_path": summary_path,
        "frames_processed": summary.get("frames_processed", 0),
        "frames_expected": summary.get("frames_total"),
    }


def create_app(
    db_path: Path,
    workspace_dir: Path,
    cv_runner: Callable[[Path, Path], dict] | None = None,
) -> FastAPI:
    workspace = Path(workspace_dir).resolve()
    uploads_dir = workspace / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    store = JobStore(Path(db_path))
    store.cleanup_incomplete_jobs()
    service = PitchVisionService(store=store, workspace_dir=workspace)

    upload_lock = threading.Lock()
    active_state: dict[str, object] = {
        "job_id": None,
        "cancel_event": None,
        "proc": None,
        "thread": None,
    }

    def _set_proc(proc: subprocess.Popen | None) -> None:
        with upload_lock:
            active_state["proc"] = proc

    def _cancel_active_upload_locked() -> tuple[threading.Thread | None, str | None]:
        old_id = active_state["job_id"]
        old_event = active_state["cancel_event"]
        old_proc = active_state["proc"]
        old_thread = active_state["thread"]
        if isinstance(old_event, threading.Event):
            old_event.set()
        if isinstance(old_proc, subprocess.Popen) and old_proc.poll() is None:
            old_proc.terminate()
            try:
                old_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                old_proc.kill()
        active_state["job_id"] = None
        active_state["cancel_event"] = None
        active_state["proc"] = None
        active_state["thread"] = None
        return (old_thread if isinstance(old_thread, threading.Thread) else None, old_id if isinstance(old_id, str) else None)

    model_lock = threading.Lock()
    warm_cache: dict[str, object] = {"bundle": None, "pnl": None, "device": None, "half": None}

    def _run_inprocess_cv(
        video_path: Path,
        output_dir: Path,
        cancel_event: threading.Event,
        progress_cb: Callable[[int, int | None], None],
    ) -> dict:
        import torch
        from backend.cv.calibration.pnlcalib_adapter import PnLCalibEngine
        from backend.cv.calibration import CalibrationConfig
        from backend.cv.pipeline.models import ModelBundle
        from backend.cv.pipeline.unified import UnifiedCVPipeline, build_upgraded_stages
        from backend.cv.team import FastTeamClassifier

        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[2] / ".ultralytics"))
        frame_stride = 2
        player_batch_size = 8
        player_imgsz = 768
        calib_stride = 12
        ball_fullscan_stride = 6
        team_lock_votes = 4

        with model_lock:
            if warm_cache["bundle"] is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                half = device == "cuda"
                warm_cache["bundle"] = ModelBundle.load(device=device, half=half, enable_pitch=False)
                warm_cache["pnl"] = PnLCalibEngine(
                    device=device,
                    half=half,
                    calib_stride=calib_stride,
                    config=CalibrationConfig(
                        pitch_length_cm=10500.0,
                        pitch_width_cm=6800.0,
                        max_recovery_frames=calib_stride,
                    ),
                )
                warm_cache["team_clf"] = (
                    FastTeamClassifier(
                        model_path=warm_cache["bundle"].team_model_path,
                        device=device,
                        half=half,
                        batch_size=32,
                    )
                    if warm_cache["bundle"].team_model_path is not None
                    else None
                )
                warm_cache["device"] = device
                warm_cache["half"] = half
            bundle = warm_cache["bundle"]
            pnl = warm_cache["pnl"]
            team_clf = warm_cache.get("team_clf")
            device = str(warm_cache["device"])
            half = bool(warm_cache["half"])

        stages = build_upgraded_stages(
            bundle,
            ball_fullscan_stride=ball_fullscan_stride,
            calibrator="pnlcalib",
            calib_stride=calib_stride,
            player_imgsz=player_imgsz,
            pnlcalib_engine=pnl,
            team_lock_votes=team_lock_votes,
            team_classifier=team_clf,
        )
        pipeline = UnifiedCVPipeline(
            stages=stages,
            device=device,
            half=half,
            frame_stride=frame_stride,
            player_batch_size=player_batch_size,
        )
        summary = pipeline.run(
            video_path,
            output_dir,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )
        return {
            "frames_jsonl_path": output_dir / "frames.jsonl",
            "run_summary_path": output_dir / "run_summary.json",
            "frames_processed": summary.get("frames_processed", 0),
            "frames_expected": summary.get("frames_expected"),
        }

    def _run_upload_worker(job_id: str, cancel_event: threading.Event, old_thread: threading.Thread | None) -> None:
        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=5.0)
        try:
            job = store.get_job(job_id)
            if job is None or cancel_event.is_set():
                return
            output = Path(job.output_dir)
            output.mkdir(parents=True, exist_ok=True)
            store.update_progress(job_id, "RUNNING", 10.0, "CV")

            def _on_progress(done: int, total: int | None) -> None:
                if cancel_event.is_set() or store.get_job(job_id) is None:
                    return
                pct = 15.0 + 65.0 * (done / total) if total and total > 0 else 50.0
                store.update_progress(job_id, "RUNNING", min(82.0, pct), "CV", done, total)

            if cv_runner is not None:
                result = cv_runner(Path(job.video_path), output)
            else:
                result = _run_inprocess_cv(Path(job.video_path), output, cancel_event, _on_progress)

            if cancel_event.is_set() or store.get_job(job_id) is None:
                return
            if not isinstance(result, dict):
                raise ValueError("CV runner must return a dict")

            frames = Path(result.get("frames_jsonl_path", output / "frames.jsonl")).resolve()
            summary_path = result.get("run_summary_path", output / "run_summary.json")
            summary_resolved = None if summary_path is None or not Path(summary_path).is_file() else Path(summary_path).resolve()
            store.update_artifacts(job_id, frames_jsonl_path=frames, run_summary_path=summary_resolved)
            processed = result.get("frames_processed", 0)
            total = result.get("frames_expected")

            if cancel_event.is_set() or store.get_job(job_id) is None:
                return
            store.update_progress(job_id, "RUNNING", 88.0, "REPORT", processed, total)
            service.generate_report_for_job(job_id)

            if cancel_event.is_set() or store.get_job(job_id) is None:
                return
            current = store.get_job(job_id)
            store.mark_completed(
                job_id,
                frames,
                summary_resolved,
                None if current is None else current.report_json_path,
                None,
            )
        except Exception as error:
            if not cancel_event.is_set() and store.get_job(job_id) is not None:
                store.mark_failed(job_id, str(error) or type(error).__name__)
        finally:
            with upload_lock:
                if active_state["job_id"] == job_id:
                    active_state["job_id"] = None
                    active_state["cancel_event"] = None
                    active_state["proc"] = None
                    active_state["thread"] = None

    def _start_upload_job(video_path: Path, safe_name: str, upload_id: str) -> dict:
        with upload_lock:
            old_thread, old_id = _cancel_active_upload_locked()
            if old_id is not None:
                store.delete_job(old_id)
            job_output_dir = workspace / "jobs" / upload_id
            job = store.create_job(
                video_path=video_path,
                output_dir=job_output_dir,
                config={"source": "upload", "filename": safe_name},
            )
            running_job = store.update_progress(job.job_id, "RUNNING", 5.0, "CV")
            cancel_event = threading.Event()
            thread = threading.Thread(
                target=_run_upload_worker,
                args=(job.job_id, cancel_event, old_thread),
                name=f"pitchvision-upload-{job.job_id[:8]}",
                daemon=True,
            )
            active_state["job_id"] = job.job_id
            active_state["cancel_event"] = cancel_event
            active_state["thread"] = thread
            thread.start()
            return asdict(running_job)

    app = FastAPI(title="PitchVision AI API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.store = store
    app.state.service = service

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return [asdict(job) for job in store.list_jobs()]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return asdict(job)

    @app.post("/api/jobs/upload", status_code=201)
    def upload_video(file: UploadFile = File(...)) -> dict:
        raw_name = file.filename or ""
        safe_name = Path(raw_name).name
        if not safe_name or Path(safe_name).suffix.lower() != ".mp4":
            raise HTTPException(status_code=400, detail="Only .mp4 video files are supported.")
        upload_id = str(uuid4())
        saved_path = uploads_dir / f"{upload_id}_{safe_name}"
        try:
            with saved_path.open("wb") as handle:
                shutil.copyfileobj(file.file, handle)
        finally:
            file.file.close()

        return _start_upload_job(saved_path, safe_name, upload_id)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict:
        with upload_lock:
            if active_state["job_id"] == job_id:
                _cancel_active_upload_locked()
            deleted = store.delete_job(job_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return {"deleted": True, "job_id": job_id}

    @app.get("/api/jobs/{job_id}/report")
    def get_job_report(job_id: str) -> dict:
        try:
            return service.get_report(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/markdown")
    def get_job_markdown(
        job_id: str,
        language: Literal["vi", "en"] = Query("vi"),
    ) -> PlainTextResponse:
        try:
            markdown = service.get_tactical_markdown(job_id, language=language)
            return PlainTextResponse(content=markdown, media_type="text/markdown; charset=utf-8")
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/ask")
    def ask_job_analyst(job_id: str, body: AskRequest) -> dict:
        try:
            answer = service.ask_analyst(job_id, question=body.question, language=body.language)
            return asdict(answer)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/radar-video")
    def get_radar_video(job_id: str) -> FileResponse:
        job = store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        try:
            if job.radar_video_path is not None and Path(job.radar_video_path).is_file():
                radar_path = Path(job.radar_video_path)
            else:
                radar_path = service.export_radar_video(job_id)
            radar_path = ensure_h264_mp4(radar_path)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return FileResponse(path=radar_path, media_type="video/mp4", filename=radar_path.name)

    @app.get("/api/jobs/{job_id}/source-video")
    def get_source_video(job_id: str) -> FileResponse:
        job = store.get_job(job_id)
        if job is None or not job.video_path or not Path(job.video_path).is_file():
            raise HTTPException(status_code=404, detail=f"Source video not found for job: {job_id}")
        video_path = Path(job.video_path)
        return FileResponse(path=video_path, media_type="video/mp4", filename=video_path.name)

    @app.get("/api/jobs/{job_id}/timeline")
    def get_job_timeline(job_id: str) -> dict:
        job = store.get_job(job_id)
        if job is None or not job.frames_jsonl_path or not Path(job.frames_jsonl_path).is_file():
            raise HTTPException(status_code=404, detail=f"Timeline data not found for job: {job_id}")
        frames_path = Path(job.frames_jsonl_path)

        total_frames = 0
        min_t: float | None = None
        max_t: float | None = None
        with frames_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                ts = row.get("timestamp_s")
                if isinstance(ts, (int, float)):
                    ts_f = float(ts)
                    min_t = ts_f if min_t is None else min(min_t, ts_f)
                    max_t = ts_f if max_t is None else max(max_t, ts_f)
                total_frames += 1

        if total_frames == 0:
            return {"job_id": job_id, "total_frames": 0, "duration_s": 0.0, "buckets": []}

        t0 = 0.0 if min_t is None else min_t
        t1 = t0 + total_frames / 25.0 if max_t is None or max_t <= t0 else max_t
        duration_s = max(0.0, t1 - t0)
        n_buckets = min(60, total_frames)
        counts = [{"n": 0, "player": 0, "ball": 0, "cal": 0} for _ in range(n_buckets)]

        idx = 0
        with frames_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                b = min(n_buckets - 1, (idx * n_buckets) // total_frames)
                bucket = counts[b]
                bucket["n"] += 1
                if len(row.get("players") or []) > 0:
                    bucket["player"] += 1
                ball = row.get("ball")
                has_ball = bool(row.get("ball_visible")) or (
                    ball is not None
                    and (
                        not isinstance(ball, dict)
                        or bool(ball.get("detected"))
                        or ball.get("pitch_position") is not None
                    )
                )
                if has_ball:
                    bucket["ball"] += 1
                cal = row.get("calibration") or {}
                cal_status = str(cal.get("status") or "").upper()
                if bool(cal.get("valid") or cal.get("homography_valid") or cal_status.startswith(("OK", "EST"))):
                    bucket["cal"] += 1
                idx += 1

        buckets = []
        for b, c in enumerate(counts):
            if c["n"] == 0:
                continue
            buckets.append(
                {
                    "index": b,
                    "t_start_s": round(t0 + (b / n_buckets) * duration_s, 3),
                    "t_end_s": round(t0 + ((b + 1) / n_buckets) * duration_s, 3),
                    "player_ratio": round(c["player"] / c["n"], 4),
                    "ball_ratio": round(c["ball"] / c["n"], 4),
                    "cal_ok_ratio": round(c["cal"] / c["n"], 4),
                }
            )
        return {
            "job_id": job_id,
            "total_frames": total_frames,
            "duration_s": round(duration_s, 3),
            "buckets": buckets,
        }

    @app.get("/api/jobs/{job_id}/overlay-frames")
    def get_job_overlay_frames(job_id: str) -> dict:
        job = store.get_job(job_id)
        if job is None or not job.frames_jsonl_path or not Path(job.frames_jsonl_path).is_file():
            raise HTTPException(status_code=404, detail=f"Overlay frames not found for job: {job_id}")

        width, height, fps = 1920, 1080, 25.0
        if job.video_path and Path(job.video_path).is_file():
            cap = cv2.VideoCapture(str(job.video_path))
            try:
                if cap.isOpened():
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                    f = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if w > 0 and h > 0:
                        width, height = w, h
                    if math.isfinite(f) and f > 0:
                        fps = round(f, 3)
            finally:
                cap.release()

        def _valid_pair(val: object) -> tuple[float, float] | None:
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                return None
            x, y = val[0], val[1]
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
                return None
            xf, yf = float(x), float(y)
            if not (math.isfinite(xf) and math.isfinite(yf)):
                return None
            return xf, yf

        frames_out: list[dict] = []
        with Path(job.frames_jsonl_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                ts = row.get("timestamp_s")
                t_val = round(float(ts), 3) if isinstance(ts, (int, float)) and math.isfinite(float(ts)) else round(len(frames_out) / fps, 3)
                cal_ok = bool((row.get("calibration") or {}).get("valid", True))

                players_out: list[list] = []
                for pl in row.get("players") or []:
                    tid = pl.get("track_id")
                    if tid is None:
                        continue
                    role = str(pl.get("role") or "").lower()
                    team_id = pl.get("team_id")
                    if role == "goalkeeper":
                        team_code = 2
                    elif role == "referee":
                        team_code = 3
                    elif team_id == 0:
                        team_code = 0
                    elif team_id == 1:
                        team_code = 1
                    else:
                        team_code = -1

                    px_pair = _valid_pair(pl.get("pixel_position"))
                    if px_pair is None:
                        bbox = pl.get("bbox_xyxy")
                        if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
                            px_pair = ((float(bbox[0]) + float(bbox[2])) / 2.0, float(bbox[3]))
                    if px_pair is None:
                        continue

                    src = str(pl.get("position_source") or "OBSERVED").upper()
                    pitch_pair = _valid_pair(pl.get("pitch_position")) if cal_ok and src not in {"MISSING", "INVALID"} else None
                    pitch_x = round(pitch_pair[0], 1) if pitch_pair is not None else None
                    pitch_y = round(pitch_pair[1], 1) if pitch_pair is not None else None
                    players_out.append([int(tid), team_code, round(px_pair[0]), round(px_pair[1]), pitch_x, pitch_y])

                ball_out: list | None = None
                ball = row.get("ball")
                if isinstance(ball, dict) and (ball.get("detected") or ball.get("pixel_position") is not None):
                    b_px = _valid_pair(ball.get("pixel_position"))
                    if b_px is None:
                        bb = ball.get("bbox_xyxy")
                        if isinstance(bb, (list, tuple)) and len(bb) == 4 and all(isinstance(v, (int, float)) for v in bb):
                            b_px = ((float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0)
                    if b_px is not None:
                        b_src = str(ball.get("position_source") or "OBSERVED").upper()
                        b_pitch = _valid_pair(ball.get("pitch_position")) if cal_ok and b_src not in {"MISSING", "INVALID"} else None
                        ball_out = [
                            round(b_px[0]),
                            round(b_px[1]),
                            round(b_pitch[0], 1) if b_pitch is not None else None,
                            round(b_pitch[1], 1) if b_pitch is not None else None,
                        ]

                frames_out.append({"t": t_val, "p": players_out, "b": ball_out})

        return {
            "job_id": job_id,
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frames_out,
        }

    return app
