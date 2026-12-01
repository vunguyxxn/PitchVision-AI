"""CLI to evaluate 5 upgraded broadcast clips against SoccerNet SN-GSR-2024 ground truth (100% CPU)."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.cv.evaluation import evaluate_clip_gsr  # noqa: E402

DEFAULT_CLIPS = ("SNGS-060", "SNGS-097", "SNGS-078", "SNGS-187", "SNGS-040")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", nargs="+", default=list(DEFAULT_CLIPS))
    parser.add_argument("--pred-root", type=Path, default=ROOT / "outputs/unified_p02_v2")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks/gsr_ground_truth_eval.json")
    args = parser.parse_args(argv)
    pred_root = args.pred_root.resolve()
    out_path = args.out.resolve()

    t0 = time.perf_counter()
    results = []
    for clip in args.clips:
        group = "challenge" if clip == "SNGS-040" else "demo"
        frames_path = pred_root / clip / "frames.jsonl"
        labels_path = ROOT / "datasets" / group / clip / "Labels-GameState.json"
        if not frames_path.is_file():
            raise FileNotFoundError(f"Missing prediction frames.jsonl: {frames_path}")
        if not labels_path.is_file():
            raise FileNotFoundError(f"Missing ground-truth Labels-GameState.json: {labels_path}")
        c_t0 = time.perf_counter()
        metrics = evaluate_clip_gsr(frames_path, labels_path)
        elapsed = round(time.perf_counter() - c_t0, 2)
        entry = {
            "clip": clip,
            "group": group,
            "predictions": str(frames_path.relative_to(ROOT)),
            "ground_truth": str(labels_path.relative_to(ROOT)),
            "eval_seconds": elapsed,
            **metrics,
        }
        results.append(entry)
        p = entry["detection_people"]
        tr = entry["tracking"]
        tm = entry["team"]
        bl_o = entry["ball"]["observed_only"]
        bl_e = entry["ball"]["observed_plus_estimated"]
        pc = entry["pitch_coordinates"]
        print(
            f"{clip:8s} ({elapsed:4.1f}s) | Det F1={p['f1']:.3f} | IDF1={tr['idf1']:.3f} IDSW={tr['id_switches']:3d} "
            f"| Team={tm['team_accuracy_pct']:.1f}% (unk {tm['team_unknown_pct']:.1f}%) "
            f"| Ball F1 obs={bl_o['f1']:.3f} +est={bl_e['f1']:.3f} "
            f"| Pitch MAE 105x68={pc['normalized_105x68_all']['mae_m']:.2f}m (raw 120x70={pc['raw_120x70_all']['mae_m']:.2f}m, clean={pc['cleaned_trajectory_105x68']['mae_m']:.2f}m)",
            flush=True,
        )

    payload = {
        "task_id": "TASK-P03-01",
        "date": "2026-12-01",
        "timezone": "Asia/Bangkok",
        "dataset": "SoccerNet/SN-GSR-2024 (rev 3cc710eb6d53a23350a3d2863311c1c0a2e645d7)",
        "predictions_root": str(pred_root.relative_to(ROOT)),
        "coordinate_mapping": {
            "normalized_105x68": "x_sn = (x_rf / L - 0.5) * 105.0, y_sn = (y_rf / W - 0.5) * 68.0",
            "raw_120x70": "x_raw = x_rf - L / 2.0, y_raw = y_rf - W / 2.0",
        },
        "total_eval_seconds": round(time.perf_counter() - t0, 2),
        "clips": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path.relative_to(ROOT)} in {payload['total_eval_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
