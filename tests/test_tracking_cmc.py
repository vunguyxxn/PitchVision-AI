"""100% CPU unit tests for SceneCutDetector, SparseOpticalFlowCMC, and CMCAwarePlayerTracker."""
import cv2
import numpy as np
import pytest
import supervision as sv

from backend.cv.tracking import (
    CMCAwarePlayerTracker,
    IDENTITY_AFFINE,
    SceneCutDetector,
    SparseOpticalFlowCMC,
    warp_boxes_xyxy,
)


def _make_textured_pitch(width: int = 1600, height: int = 900, seed: int = 42) -> np.ndarray:
    """Create a rich textured synthetic pitch canvas with crisp corners for optical flow."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (40, 125, 45)  # green grass BGR
    # Mower stripes
    for x in range(0, width, 80):
        if (x // 80) % 2 == 0:
            canvas[:, x : x + 80] = (34, 112, 39)
    # White pitch lines & center circle
    cv2.rectangle(canvas, (100, 100), (width - 100, height - 100), (235, 235, 235), 4)
    cv2.line(canvas, (width // 2, 100), (width // 2, height - 100), (235, 235, 235), 4)
    cv2.circle(canvas, (width // 2, height // 2), 120, (235, 235, 235), 4)
    # Stadium ad boards & crowd texture (strong Shi-Tomasi corners)
    for _ in range(450):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(20, height - 20))
        sz = int(rng.integers(4, 14))
        color = tuple(int(v) for v in rng.integers(60, 240, size=3))
        cv2.rectangle(canvas, (cx, cy), (cx + sz, cy + sz), color, -1)
    return canvas


def _crop_view(canvas: np.ndarray, ox: int, oy: int, w: int = 1280, h: int = 720) -> np.ndarray:
    return canvas[oy : oy + h, ox : ox + w].copy()


def _det(boxes: list[list[float]], class_ids: list[int], confs: list[float] | None = None) -> sv.Detections:
    arr = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    cls = np.array(class_ids, dtype=int)
    conf = np.array(confs if confs is not None else [0.95] * len(class_ids), dtype=np.float32)
    return sv.Detections(xyxy=arr, class_id=cls, confidence=conf)


# ---------------------------------------------------------------------------
# 1. SceneCutDetector
# ---------------------------------------------------------------------------


def test_scene_cut_smooth_pan_vs_hard_cut():
    canvas = _make_textured_pitch(1600, 900)
    det = SceneCutDetector(hist_diff_threshold=0.35, gray_mad_threshold=30.0)

    # First frame initializes detector
    r0 = det.update(_crop_view(canvas, 100, 80))
    assert r0.is_cut is False

    # Smooth broadcast pan across 5 frames -> never triggers cut
    for step in range(1, 6):
        r = det.update(_crop_view(canvas, 100 + step * 15, 80 + step * 3))
        assert r.is_cut is False

    # Hard cut to bright studio/replay frame (both color histogram & luma jump sharply)
    hard_cut_frame = np.full((720, 1280, 3), (245, 240, 250), dtype=np.uint8)
    r_cut = det.update(hard_cut_frame)
    assert r_cut.is_cut is True
    assert r_cut.hist_diff >= 0.35
    assert r_cut.gray_mad >= 30.0

    # Reset clears memory so next frame is treated as fresh start
    det.reset()
    r_after = det.update(_crop_view(canvas, 100, 80))
    assert r_after.is_cut is False
    assert r_after.hist_diff == 0.0


# ---------------------------------------------------------------------------
# 2. SparseOpticalFlowCMC & warp_boxes_xyxy
# ---------------------------------------------------------------------------


def test_sparse_optical_flow_cmc_recovers_translation_with_foreground_mask():
    canvas = _make_textured_pitch(1600, 900)
    # Camera viewport shifts by (-25, -8) on canvas => scene moves by (+25, +8) in image coords
    f0 = _crop_view(canvas, 150, 100, 1280, 720)
    f1 = _crop_view(canvas, 125, 92, 1280, 720)

    # Paint a large moving foreground distractor moving in the OPPOSITE direction
    fg0 = np.array([[500.0, 250.0, 720.0, 520.0]], dtype=np.float32)
    fg1 = np.array([[440.0, 230.0, 660.0, 500.0]], dtype=np.float32)
    cv2.rectangle(f0, (500, 250), (720, 520), (255, 255, 255), -1)
    cv2.rectangle(f1, (440, 230), (660, 500), (255, 255, 255), -1)

    cmc = SparseOpticalFlowCMC(max_width=640)
    r0 = cmc.estimate(f0, mask_boxes_xyxy=fg0)
    assert r0.valid is False

    r1 = cmc.estimate(f1, mask_boxes_xyxy=fg1)
    assert r1.valid is True
    assert r1.num_inliers >= 20
    dx = float(r1.affine_2x3[0, 2])
    dy = float(r1.affine_2x3[1, 2])
    assert abs(dx - 25.0) < 1.5, f"Expected dx≈25.0, got {dx:.2f}"
    assert abs(dy - 8.0) < 1.5, f"Expected dy≈8.0, got {dy:.2f}"

    # Verify box warping matches estimated translation
    box = np.array([[400.0, 300.0, 460.0, 420.0]], dtype=np.float32)
    warped = warp_boxes_xyxy(box, r1.affine_2x3)
    assert abs(float(warped[0, 0]) - 425.0) < 1.5
    assert abs(float(warped[0, 1]) - 308.0) < 1.5


def test_sparse_optical_flow_cmc_safe_fallback_on_blank_frames():
    cmc = SparseOpticalFlowCMC()
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    assert cmc.estimate(blank).valid is False
    r = cmc.estimate(blank)
    assert r.valid is False
    assert np.allclose(r.affine_2x3, IDENTITY_AFFINE)
    assert warp_boxes_xyxy(np.zeros((0, 4), dtype=np.float32), IDENTITY_AFFINE).shape == (0, 4)


# ---------------------------------------------------------------------------
# 3. CMCAwarePlayerTracker
# ---------------------------------------------------------------------------


def test_cmc_tracker_stitches_rapid_pan_track_drop():
    """Rapid pan + 2-frame occlusion causes ByteTrack to spawn a new ID; CMC stitches it back."""
    canvas = _make_textured_pitch(2000, 900)
    tracker = CMCAwarePlayerTracker(
        minimum_consecutive_frames=1,
        max_stitch_frames=10,
        stitch_iou_threshold=0.35,
    )

    # Start viewport at ox=400, pan left by 28 px/frame -> image shifts by (+28, 0) per frame
    ox = 400
    box = np.array([300.0, 260.0, 355.0, 390.0], dtype=np.float32)

    # Frames 0..2: establish track smoothly
    initial_cid = None
    for fid in range(3):
        frame = _crop_view(canvas, ox, 80, 1280, 720)
        out = tracker.update(fid, _det([box.tolist()], [2]), frame_bgr=frame)
        assert len(out) == 1
        initial_cid = int(out.tracker_id[0])
        ox -= 28
        box = box + np.array([28.0, 0.0, 28.0, 0.0], dtype=np.float32)

    # Frames 3..4: 2-frame occlusion while camera keeps panning rapidly (+56 px total shift)
    for fid in (3, 4):
        frame = _crop_view(canvas, ox, 80, 1280, 720)
        out = tracker.update(fid, sv.Detections.empty(), frame_bgr=frame)
        assert len(out) == 0
        ox -= 28
        box = box + np.array([28.0, 0.0, 28.0, 0.0], dtype=np.float32)

    # Frames 5..7: player reappears 84 px away from last seen pixel box; ByteTrack takes
    # 1-2 frames to confirm a brand-new raw ID, and CMC-warped lost box stitches it back!
    reappeared_cid = None
    for fid in (5, 6, 7):
        frame = _crop_view(canvas, ox, 80, 1280, 720)
        out = tracker.update(fid, _det([box.tolist()], [2]), frame_bgr=frame)
        if len(out) == 1:
            reappeared_cid = int(out.tracker_id[0])
            break
        ox -= 28
        box = box + np.array([28.0, 0.0, 28.0, 0.0], dtype=np.float32)

    assert reappeared_cid == initial_cid

    stats = tracker.get_stats()
    assert stats["stitched_merges"] >= 1
    assert stats["canonical_ids"] < stats["raw_bytetrack_ids"]
    assert stats["cmc_valid_frames"] >= 4


def test_cmc_tracker_enforces_one_to_one_uniqueness():
    """Two adjacent players reappearing on the same frame must never receive duplicate IDs."""

    class _MockByteTrack:
        def __init__(self):
            self.step = 0

        def reset(self):
            self.step = 0

        def update_with_detections(self, dets: sv.Detections) -> sv.Detections:
            self.step += 1
            if len(dets) == 0:
                return dets
            base = 1 if self.step == 1 else 100
            dets.tracker_id = np.arange(base, base + len(dets), dtype=int)
            return dets

    tracker = CMCAwarePlayerTracker(
        max_stitch_frames=5,
        stitch_iou_threshold=0.35,
        byte_track=_MockByteTrack(),
    )
    box_a = [100.0, 100.0, 150.0, 220.0]
    box_b = [125.0, 100.0, 175.0, 220.0]  # overlapping neighbor

    out0 = tracker.update(0, _det([box_a, box_b], [2, 2]))
    ids0 = list(out0.tracker_id)
    assert len(set(ids0)) == 2

    # Drop for 1 frame
    tracker.update(1, sv.Detections.empty())

    # Reappear with brand-new raw IDs 100, 101 -> stitched 1-to-1 with zero duplicate canonical IDs
    out2 = tracker.update(2, _det([box_a, box_b], [2, 2]))
    ids2 = list(out2.tracker_id)
    assert len(set(ids2)) == 2
    assert set(ids2) == set(ids0)


def test_cmc_tracker_enforces_class_isolation():
    """A lost player (class 2) must NEVER be stitched to a newly appearing referee (class 3)."""

    class _MockByteTrack:
        def __init__(self):
            self.next_id = 1

        def reset(self):
            self.next_id = 1

        def update_with_detections(self, dets: sv.Detections) -> sv.Detections:
            if len(dets) == 0:
                return dets
            dets.tracker_id = np.arange(self.next_id, self.next_id + len(dets), dtype=int)
            self.next_id += len(dets)
            return dets

    tracker = CMCAwarePlayerTracker(max_stitch_frames=5, stitch_iou_threshold=0.35, byte_track=_MockByteTrack())
    box = [200.0, 150.0, 250.0, 270.0]

    out0 = tracker.update(0, _det([box], [2]))  # player
    player_cid = int(out0.tracker_id[0])

    tracker.update(1, sv.Detections.empty())

    out2 = tracker.update(2, _det([box], [3]))  # referee at exact same box
    ref_cid = int(out2.tracker_id[0])
    assert ref_cid != player_cid
    assert tracker.get_stats()["stitched_merges"] == 0


def test_cmc_tracker_reset_prevents_cross_cut_stitching():
    """Calling reset() on a scene cut must prevent stitching across the cut."""

    class _MockByteTrack:
        def __init__(self):
            self.next_id = 1

        def reset(self):
            self.next_id = 1

        def update_with_detections(self, dets: sv.Detections) -> sv.Detections:
            if len(dets) == 0:
                return dets
            dets.tracker_id = np.arange(self.next_id, self.next_id + len(dets), dtype=int)
            self.next_id += len(dets)
            return dets

    tracker = CMCAwarePlayerTracker(max_stitch_frames=10, stitch_iou_threshold=0.35, byte_track=_MockByteTrack())
    box = [300.0, 200.0, 350.0, 320.0]

    out0 = tracker.update(0, _det([box], [2]))
    pre_cut_cid = int(out0.tracker_id[0])

    # Hard scene cut -> reset tracker
    tracker.reset()

    out1 = tracker.update(1, _det([box], [2]))
    post_cut_cid = int(out1.tracker_id[0])
    assert post_cut_cid != pre_cut_cid
    assert tracker.get_stats()["stitched_merges"] == 0
