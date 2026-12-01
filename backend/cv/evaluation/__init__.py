"""CPU ground-truth evaluation utilities against SoccerNet SN-GSR-2024."""
from backend.cv.evaluation.gsr_eval import (
    evaluate_clip_gsr,
    match_boxes_iou,
    roboflow_to_soccernet_normalized,
    roboflow_to_soccernet_raw_centered,
)

__all__ = [
    "evaluate_clip_gsr",
    "match_boxes_iou",
    "roboflow_to_soccernet_normalized",
    "roboflow_to_soccernet_raw_centered",
]
