"""Sequential TASK-P02-05 real runs and auditable comparison to immutable telemetry."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.cv.pipeline.schema import BallRecord, CalibrationRecord, FrameRecord, PlayerRecord

CLIPS = ("SNGS-060", "SNGS-097", "SNGS-078", "SNGS-187", "SNGS-040")
PROTECTED = [ROOT / "backend/cv/adapters/roboflow_adapter.py",
             ROOT / "backend/cv/pipeline/baseline.py", *sorted((ROOT / "benchmarks").glob("baseline_*.json"))]
EXPECTED_HASHES = {
    "backend/cv/adapters/roboflow_adapter.py": "7e0adabaebb83414104c0f927728f006729f817f4bf78e765718cb302b60ec86",
    "backend/cv/pipeline/baseline.py": "116df1ea0b912dae38f6cf6b2a6f384ceb86b56ed27556138cf8e25910d483a5",
    "benchmarks/baseline_telemetry.json": "03ceb1b42911ac31e04f739eba3a8c8a6d5b1455f043aed5c2656a1a65111d4e",
}


def protected_hashes():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in PROTECTED}


def audit_frames(path):
    frames = 0
    known_team = 0
    total_outfield = 0
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        rec = FrameRecord(
            row["frame_id"], row["timestamp_s"], CalibrationRecord(**row["calibration"]),
            [PlayerRecord(**p) for p in row["players"]],
            None if row["ball"] is None else BallRecord(**row["ball"]), row["keypoints_xy"])
        if rec.frame_id != frames:
            raise ValueError("nonsequential exported frame")
        for p in rec.players:
            if p.class_id == 2:
                total_outfield += 1
                known_team += int(p.team_id is not None)
        frames += 1
    return {"exported_frames": frames, "schema_violations": 0,
            "outfield_records": total_outfield, "known_team_records": known_team,
            "known_team_rate_pct": 100 * known_team / total_outfield if total_outfield else None}


def comparison(before, after):
    pitch = before["pitch_and_homography"]
    ball = before["ball_detection"]
    n = after["frames_processed"]
    old_n = before["frames"]
    pairs = {
        "processing_fps": (old_n / before["elapsed_seconds"], after["processing_fps"]),
        "elapsed_seconds": (before["elapsed_seconds"], after["elapsed_seconds"]),
        "peak_vram_bytes": (None, after["peak_vram_bytes"]),
        "siglip_skip_pct": (0.0, after["siglip_skip_pct"]),
        "calibration_observed_pct": (100 * pitch["frames_homography_ok"] / old_n,
                                     100 * after["calibration_observed_frames"] / n),
        "calibration_estimated_pct": (0.0, 100 * after["calibration_estimated_frames"] / n),
        "calibration_missing_pct": (100 * pitch["frames_homography_fail"] / old_n,
                                    100 * after["calibration_missing_frames"] / n),
        "calibration_status_counts": (None, after["calibration_status_counts"]),
        "reproj_err_px_median": (pitch["reproj_err_px_median"], after["reproj_err_px_median"]),
        "out_of_pitch_rate_pct": (pitch["out_of_pitch_rate_pct"], after["out_of_pitch_rate_pct"]),
        "step_jumps_gt_2m_pct": (pitch["step_jumps_gt_2m_pct"], after["step_jumps_gt_2m_pct"]),
        "team_flip_rate_pct": (before["team_classification"]["track_team_flip_rate_pct"],
                                after["team_flip_rate_pct"]),
        "unique_tracks": (before["player_tracking"]["unique_player_tracks"],
                          after["unique_tracks"]),
        "raw_bytetrack_ids": (before["player_tracking"]["unique_player_tracks"],
                              after.get("raw_bytetrack_ids")),
        "canonical_ids": (None, after.get("canonical_ids")),
        "stitched_merges": (0, after.get("stitched_merges")),
        "scene_cuts_detected": (0, after.get("scene_cuts_detected")),
        "ball_observed_pct": (ball["tracked_coverage_pct"], 100 * after["ball_observed_frames"] / n),
        "ball_estimated_pct": (0.0, 100 * after["ball_estimated_frames"] / n),
        "ball_missing_pct": (100 - ball["tracked_coverage_pct"], 100 * after["ball_missing_frames"] / n),
        "ball_roi_pct": (0.0, 100 * after["ball_roi_frames"] / n),
    }
    return {key: {"before": pair[0], "after": pair[1]} for key, pair in pairs.items()}


def main():
    hashes = protected_hashes()
    if any(hashes.get(key) != value for key, value in EXPECTED_HASHES.items()):
        raise RuntimeError("protected source/baseline hash differs from recorded pre-run value")
    baseline = {row["clip"]: row for row in json.loads((ROOT / "benchmarks/baseline_telemetry.json").read_text())}
    target = ROOT / "benchmarks/p02_upgraded_benchmark.json"
    document = {
        "task_id": "TASK-P04-01", "date": "2026-12-01", "timezone": "Asia/Bangkok",
        "baseline_source": "benchmarks/baseline_telemetry.json",
        "device": "cuda", "half": True, "execution": "sequential, one subprocess per clip",
        "versions": {p: version(p) for p in ("torch", "torchvision", "ultralytics", "supervision", "numpy", "opencv-python")},
        "protected_hashes_before": hashes,
        "comparison_notes": [
            "Before FPS is frames/elapsed_seconds from combined Phase 01 telemetry, not standalone mode FPS.",
            "Before ball coverage is evaluated at stride 10; after is dense every frame. Denominators differ.",
            "Before per-clip VRAM and detailed calibration failure statuses are absent; null means unavailable.",
            "Before had no team query skipping, no estimated calibration/ball coordinates, and no ball ROI scheduling.",
            "After reprojection uses accepted inliers/OK frames and validation-filtered projections; sample counts are retained.",
            "Out-of-pitch and >2m steps use outfield players and consecutive valid in-pitch frame projections, matching the baseline algorithm.",
            "Team flips compare successive known labels on a track (including gaps), as in baseline; UNKNOWNs do not count as labels.",
            "Lower conditional errors or flips do not establish accuracy improvements without coverage/ground truth.",
            "No calibration validation thresholds, orientation or horizon checks were disabled.",
        ],
        "runs": [],
    }
    env = {**os.environ, "YOLO_CONFIG_DIR": str(ROOT / ".ultralytics"), "PYTHONDONTWRITEBYTECODE": "1"}
    for clip in CLIPS:
        video = ROOT / "datasets" / ("challenge" if clip == "SNGS-040" else "demo") / clip / "video.mp4"
        output = ROOT / "outputs/unified_p04_v1" / clip
        if (output / "run_summary.json").exists():
            raise RuntimeError(f"refusing to overwrite completed run: {output}")
        output.mkdir(parents=True, exist_ok=True)
        command = [str(ROOT / ".venv/Scripts/python.exe"), "-B", "-m", "backend.cv.pipeline.unified",
                   "--input", str(video), "--output", str(output), "--device", "cuda",
                   "--engine", "upgraded", "--half"]
        print(f"START {clip}: {subprocess.list2cmdline(command)}", flush=True)
        with (output / "console.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            document["failed_run"] = {"clip": clip, "exit_code": result.returncode, "command": command}
            target.write_text(json.dumps(document, indent=2) + "\n")
            raise RuntimeError(f"{clip} exited {result.returncode}; see {output / 'console.log'}")
        summary = json.loads((output / "run_summary.json").read_text())
        audit = audit_frames(output / "frames.jsonl")
        if summary["frames_processed"] != 750 or audit["exported_frames"] != 750:
            raise RuntimeError(f"incomplete run: {clip}")
        document["runs"].append({"clip": clip, "command": command, "exit_code": result.returncode,
                                 "audit": audit, "before": baseline[clip], "after": summary,
                                 "comparison": comparison(baseline[clip], summary)})
        document["protected_hashes_after"] = protected_hashes()
        if document["protected_hashes_after"] != hashes:
            raise RuntimeError("protected file changed during benchmark")
        target.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"DONE": clip, "frames": summary["frames_processed"], "fps": summary["processing_fps"],
                          "calibration_status_counts": summary["calibration_status_counts"], "audit": audit}), flush=True)


if __name__ == "__main__":
    main()
