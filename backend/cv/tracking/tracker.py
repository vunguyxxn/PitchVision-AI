"""CMC-aware player tracker wrapping supervision ByteTrack with 1-to-1 lost-track stitching."""
from dataclasses import dataclass

import numpy as np
import supervision as sv

from backend.cv.tracking.cmc import SparseOpticalFlowCMC, warp_boxes_xyxy


@dataclass
class _TrackState:
    bbox_xyxy: np.ndarray
    class_id: int
    last_frame_id: int


def _iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


class CMCAwarePlayerTracker:
    """Wrap sv.ByteTrack with sparse optical-flow CMC and 1-to-1 lost-track stitching.

    Guarantees:
    - Never merges tracks of different class_id (player vs goalkeeper vs referee).
    - Never assigns duplicate canonical track_ids within the same frame.
    - Never stitches across a scene cut when reset() is called.
    """

    def __init__(
        self,
        minimum_consecutive_frames: int = 3,
        max_stitch_frames: int = 10,
        stitch_iou_threshold: float = 0.35,
        cmc: SparseOpticalFlowCMC | None = None,
        byte_track: sv.ByteTrack | None = None,
    ) -> None:
        self.minimum_consecutive_frames = int(minimum_consecutive_frames)
        self.max_stitch_frames = int(max_stitch_frames)
        self.stitch_iou_threshold = float(stitch_iou_threshold)
        self._cmc = cmc if cmc is not None else SparseOpticalFlowCMC()
        self._byte_track = (
            byte_track
            if byte_track is not None
            else sv.ByteTrack(minimum_consecutive_frames=self.minimum_consecutive_frames)
        )

        self._raw_to_canonical: dict[int, int] = {}
        self._active_tracks: dict[int, _TrackState] = {}
        self._lost_tracks: dict[int, _TrackState] = {}
        self._next_canonical_id: int = 1

        self._seen_raw_ids: set[int] = set()
        self._seen_canonical_ids: set[int] = set()
        self._stitched_merges: int = 0
        self._cmc_valid_frames: int = 0

    def reset(self) -> None:
        """Clear all active/lost track buffers and CMC history on a hard scene cut."""
        self._byte_track.reset()
        self._cmc.reset()
        self._raw_to_canonical.clear()
        self._active_tracks.clear()
        self._lost_tracks.clear()

    def _allocate_canonical_id(self, preferred: int | None, used_in_frame: set[int]) -> int:
        if preferred is not None and preferred not in self._seen_canonical_ids and preferred not in used_in_frame:
            self._next_canonical_id = max(self._next_canonical_id, preferred + 1)
            return preferred
        while self._next_canonical_id in self._seen_canonical_ids or self._next_canonical_id in used_in_frame:
            self._next_canonical_id += 1
        cid = self._next_canonical_id
        self._next_canonical_id += 1
        return cid

    def update(
        self,
        frame_id: int,
        detections: sv.Detections,
        frame_bgr: np.ndarray | None = None,
    ) -> sv.Detections:
        # 1. Estimate camera motion and warp lost-track boxes forward into current frame
        last_affine: np.ndarray | None = None
        if frame_bgr is not None:
            mask_boxes = detections.xyxy if len(detections) > 0 else None
            cmc_res = self._cmc.estimate(frame_bgr, mask_boxes_xyxy=mask_boxes)
            if cmc_res.valid:
                self._cmc_valid_frames += 1
                last_affine = cmc_res.affine_2x3
                for state in self._lost_tracks.values():
                    state.bbox_xyxy = warp_boxes_xyxy(state.bbox_xyxy, last_affine)

        # 2. Drop expired lost tracks
        expired = [
            cid for cid, st in self._lost_tracks.items() if (frame_id - st.last_frame_id) > self.max_stitch_frames
        ]
        for cid in expired:
            del self._lost_tracks[cid]

        # 3. Run underlying ByteTrack
        tracked = self._byte_track.update_with_detections(detections)

        if len(tracked) == 0 or tracked.tracker_id is None:
            for cid, st in self._active_tracks.items():
                if last_affine is not None:
                    st.bbox_xyxy = warp_boxes_xyxy(st.bbox_xyxy, last_affine)
                self._lost_tracks[cid] = st
            self._active_tracks.clear()
            return tracked

        raw_ids = [int(tid) for tid in tracked.tracker_id]
        class_ids = (
            [int(c) for c in tracked.class_id] if tracked.class_id is not None else [0] * len(raw_ids)
        )
        boxes = tracked.xyxy

        # 4. Separate already-mapped raw IDs from brand-new raw IDs
        canonical_out: list[int | None] = [None] * len(raw_ids)
        used_canonical_ids: set[int] = set()
        new_indices: list[int] = []

        for idx, raw_id in enumerate(raw_ids):
            self._seen_raw_ids.add(raw_id)
            if raw_id in self._raw_to_canonical:
                cid = self._raw_to_canonical[raw_id]
                if cid not in used_canonical_ids:
                    canonical_out[idx] = cid
                    used_canonical_ids.add(cid)
                    self._lost_tracks.pop(cid, None)
                else:
                    # Guard against any pathological collision
                    new_indices.append(idx)
            else:
                new_indices.append(idx)

        # 4b. Move active tracks missing from already-mapped IDs into lost_tracks
        #     (warped by last_affine) so 0-frame pan switches can also be stitched.
        for prev_cid, prev_state in list(self._active_tracks.items()):
            if prev_cid not in used_canonical_ids:
                if last_affine is not None:
                    prev_state.bbox_xyxy = warp_boxes_xyxy(prev_state.bbox_xyxy, last_affine)
                self._lost_tracks[prev_cid] = prev_state
                del self._active_tracks[prev_cid]

        # 5. 1-to-1 greedy IoU stitching of brand-new raw IDs against CMC-warped lost tracks
        if new_indices and self._lost_tracks:
            candidates: list[tuple[float, int, int, int]] = []
            for idx in new_indices:
                det_box = boxes[idx]
                det_cls = class_ids[idx]
                raw_id = raw_ids[idx]
                for lost_cid, lost_state in self._lost_tracks.items():
                    if lost_cid in used_canonical_ids:
                        continue
                    if lost_state.class_id != det_cls:
                        continue
                    iou = _iou_xyxy(det_box, lost_state.bbox_xyxy)
                    if iou >= self.stitch_iou_threshold:
                        candidates.append((iou, idx, raw_id, lost_cid))

            candidates.sort(key=lambda item: item[0], reverse=True)
            matched_det_indices: set[int] = set()
            for _iou, idx, raw_id, lost_cid in candidates:
                if idx in matched_det_indices or lost_cid in used_canonical_ids:
                    continue
                canonical_out[idx] = lost_cid
                self._raw_to_canonical[raw_id] = lost_cid
                used_canonical_ids.add(lost_cid)
                matched_det_indices.add(idx)
                self._lost_tracks.pop(lost_cid, None)
                self._stitched_merges += 1

        # 6. Allocate fresh canonical IDs for any remaining unmatched brand-new tracks
        for idx in new_indices:
            if canonical_out[idx] is None:
                raw_id = raw_ids[idx]
                cid = self._allocate_canonical_id(preferred=raw_id, used_in_frame=used_canonical_ids)
                canonical_out[idx] = cid
                self._raw_to_canonical[raw_id] = cid
                used_canonical_ids.add(cid)

        # 7. Update active & lost track buffers
        next_active: dict[int, _TrackState] = {}
        for idx, cid in enumerate(canonical_out):
            assert cid is not None
            self._seen_canonical_ids.add(cid)
            next_active[cid] = _TrackState(
                bbox_xyxy=np.asarray(boxes[idx], dtype=np.float32).copy(),
                class_id=class_ids[idx],
                last_frame_id=frame_id,
            )

        for prev_cid, prev_state in self._active_tracks.items():
            if prev_cid not in next_active:
                if last_affine is not None:
                    prev_state.bbox_xyxy = warp_boxes_xyxy(prev_state.bbox_xyxy, last_affine)
                self._lost_tracks[prev_cid] = prev_state
        self._active_tracks = next_active

        # 8. Return detections with canonical tracker_ids
        tracked.tracker_id = np.array(canonical_out, dtype=int)
        return tracked

    def get_stats(self) -> dict[str, int]:
        return {
            "raw_bytetrack_ids": len(self._seen_raw_ids),
            "canonical_ids": len(self._seen_canonical_ids),
            "stitched_merges": self._stitched_merges,
            "cmc_valid_frames": self._cmc_valid_frames,
        }
