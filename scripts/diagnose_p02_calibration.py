"""CPU replay of exported validation failures, without changing engine acceptance."""
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cv.calibration import CalibrationConfig, estimate_homography_ransac, validate_homography
from backend.cv.calibration.validator import pitch_anchors
from sports.configs.soccer import SoccerPitchConfiguration


def diagnose(directory: Path):
    vertices = np.asarray(SoccerPitchConfiguration().vertices, dtype=float)
    config = CalibrationConfig()
    reasons = Counter()
    samples = []
    count = 0
    for line in (directory / "frames.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row["calibration"]["status"] != "VALIDATION_FAILED":
            continue
        count += 1
        xy = np.asarray(row["keypoints_xy"], dtype=float)
        estimate = estimate_homography_ransac(xy, vertices, config=config)
        # Confidence is not exported; replay is only comparable when the finite
        # image-coordinate filtering yields the identical original point count.
        if estimate.num_keypoints != row["calibration"]["num_keypoints"]:
            reasons["NOT_REPLAYED: confidence-filtered count differs"] += 1
            continue
        if estimate.status != "VALIDATION_FAILED":
            reasons[f"NOT_REPRODUCED: {estimate.status}"] += 1
            continue
        inverse, mask = cv2.findHomography(estimate.dst_cm, estimate.src_px, cv2.RANSAC,
                                          config.ransac_reproj_threshold_px)
        if inverse is None:
            reasons["NOT_REPRODUCED: solver failed"] += 1
            continue
        try:
            matrix = np.linalg.inv(inverse)
            valid, reason, error = validate_homography(matrix, estimate.src_px, estimate.dst_cm,
                                                       mask, config)
            denominators = np.column_stack((pitch_anchors(config), np.ones(5))) @ inverse[2]
            sample = {"frame_id": row["frame_id"], "num_keypoints": estimate.num_keypoints,
                      "num_inliers": int(mask.sum()), "reason": reason,
                      "reprojection_error_px_if_computed": error,
                      "pitch_anchor_denominators": denominators.tolist(),
                      "diagnostic_H_pitch_to_image": inverse.tolist()}
            reasons[reason if not valid else "NOT_REPRODUCED: valid"] += 1
            if len(samples) < 10:
                samples.append(sample)
        except np.linalg.LinAlgError:
            reasons["singular inverse"] += 1
    report = {"validation_failed_frames": count, "reason_counts": dict(reasons), "samples": samples,
              "method": "CPU RANSAC replay of exported keypoints; confidence-filtered point count must match",
              "validation_changed": False}
    path = directory / "calibration_diagnostics.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(directory.name, json.dumps(report["reason_counts"]))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        diagnose(ROOT / "outputs/unified_p02_upgraded" / name)
