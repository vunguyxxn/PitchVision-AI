"""CPU Camera-Motion-Compensated tracking and scene-cut detection."""
from backend.cv.tracking.cmc import CMCResult, IDENTITY_AFFINE, SparseOpticalFlowCMC, warp_boxes_xyxy
from backend.cv.tracking.scene_cut import SceneCutDetector, SceneCutResult
from backend.cv.tracking.tracker import CMCAwarePlayerTracker

__all__ = [
    "CMCResult",
    "IDENTITY_AFFINE",
    "SparseOpticalFlowCMC",
    "warp_boxes_xyxy",
    "SceneCutDetector",
    "SceneCutResult",
    "CMCAwarePlayerTracker",
]
