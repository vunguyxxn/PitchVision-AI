"""CPU-only BGR radar drawing with explicit position-evidence styles."""
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import shutil
import subprocess
from uuid import uuid4

import cv2
import numpy as np

TEAM_COLORS = {0: (255, 180, 0), 1: (180, 50, 255), None: (0, 215, 255)}
BACKGROUND = (35, 95, 40)


@dataclass(frozen=True)
class RadarConfig:
    pitch_length_m: float = 105.0
    pitch_width_m: float = 68.0
    width_px: int = 630
    height_px: int = 408
    padding_px: int = 24

    def __post_init__(self):
        if any(not np.isfinite(v) or v <= 0 for v in (self.pitch_length_m, self.pitch_width_m)):
            raise ValueError("pitch dimensions must be finite and positive")
        for name in ("width_px", "height_px", "padding_px"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < (0 if name == "padding_px" else 1):
                raise ValueError("pixel sizes must be positive integers; padding nonnegative")


def _geometry(config):
    scale = min(config.width_px / config.pitch_length_m, config.height_px / config.pitch_width_m)
    origin = np.array([config.padding_px + (config.width_px - scale * config.pitch_length_m) / 2,
                       config.padding_px + (config.height_px - scale * config.pitch_width_m) / 2])
    return scale, origin


def draw_fifa_pitch(config: RadarConfig | None = None) -> np.ndarray:
    """Use isotropic meter scaling, with letterboxing for custom canvas ratios."""
    c = config or RadarConfig()
    scale, origin = _geometry(c)
    image = np.full((c.height_px + 2*c.padding_px, c.width_px + 2*c.padding_px, 3), BACKGROUND, np.uint8)
    white = (225, 240, 225)

    def point(x, y):
        return tuple(np.rint(origin + scale * np.array([x, y])).astype(int))

    def rectangle(x1, y1, x2, y2):
        cv2.rectangle(image, point(x1, y1), point(x2, y2), white, 1, cv2.LINE_AA)

    length, width = c.pitch_length_m, c.pitch_width_m
    rectangle(0, 0, length, width)
    cv2.line(image, point(length/2, 0), point(length/2, width), white, 1, cv2.LINE_AA)
    cv2.circle(image, point(length/2, width/2), round(9.15*scale), white, 1, cv2.LINE_AA)
    cv2.circle(image, point(length/2, width/2), 2, white, -1)
    for right in (False, True):
        for depth, box_width in ((16.5, 40.32), (5.5, 18.32)):
            x1, x2 = (length-depth, length) if right else (0, depth)
            rectangle(x1, (width-box_width)/2, x2, (width+box_width)/2)
        cv2.circle(image, point(length-11 if right else 11, width/2), 2, white, -1)
    return image


def _usable_position(record, config):
    if record.get("position_source") not in ("OBSERVED", "ESTIMATED"):
        return None
    position = record.get("pitch_position")
    if position is None:
        return None
    point = np.asarray(position, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        return None
    if not (0 <= point[0] <= config.pitch_length_m and 0 <= point[1] <= config.pitch_width_m):
        return None
    return point


def render_radar_frame(frame_dict: dict, config: RadarConfig | None = None,
                       voronoi_grid: list[list[int]] | None = None) -> np.ndarray:
    c = config or RadarConfig()
    image = draw_fifa_pitch(c)
    scale, origin = _geometry(c)
    calibration = frame_dict.get("calibration") or {}
    valid = calibration.get("valid") is True
    if voronoi_grid is not None and valid:
        grid = np.asarray(voronoi_grid)
        if grid.ndim != 2 or not grid.size or not np.isin(grid, [-1, 0, 1]).all():
            raise ValueError("voronoi_grid must be a nonempty 2D owner grid (-1,0,1)")
        colors = np.full((*grid.shape, 3), BACKGROUND, np.uint8)
        for team in (0, 1):
            colors[grid == team] = TEAM_COLORS[team]
        x, y = np.rint(origin).astype(int)
        width, height = round(scale*c.pitch_length_m), round(scale*c.pitch_width_m)
        tint = cv2.resize(colors, (width, height), interpolation=cv2.INTER_NEAREST)
        image[y:y+height, x:x+width] = cv2.addWeighted(image[y:y+height, x:x+width], .84, tint, .16, 0)
    if valid:
        for record in list(frame_dict.get("players", [])) + ([frame_dict["ball"]] if frame_dict.get("ball") else []):
            point = _usable_position(record, c)
            if point is None:
                continue
            ball = record is frame_dict.get("ball")
            color = (245, 245, 245) if ball else (90, 230, 255) if record.get("role") == "referee" else TEAM_COLORS.get(record.get("team_id"), TEAM_COLORS[None])
            center = tuple(np.rint(origin + scale*point).astype(int))
            cv2.circle(image, center, 4 if ball else 5, color,
                       -1 if record["position_source"] == "OBSERVED" else 2, cv2.LINE_AA)
            if not ball and record.get("track_id") is not None:
                cv2.putText(image, str(record["track_id"]), (center[0]+7, center[1]-5),
                            cv2.FONT_HERSHEY_SIMPLEX, .3, color, 1, cv2.LINE_AA)
    estimated = calibration.get("source") == "ESTIMATED" or calibration.get("status") == "RECOVERED_FLOW"
    badge = "CAL: MISSING" if not valid else "CAL: FLOW (EST)" if estimated else "CAL: OK"
    cv2.rectangle(image, (2, 2), (165, 21), (20, 30, 20), -1)
    cv2.putText(image, badge, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .4,
                (100, 230, 100) if valid else (90, 90, 255), 1, cv2.LINE_AA)
    return image


def compose_radar_overlay(video_frame_bgr: np.ndarray, radar_bgr: np.ndarray,
                           opacity: float = .78, width_ratio: float = .36) -> np.ndarray:
    for image in (video_frame_bgr, radar_bgr):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not all(image.shape[:2]):
            raise ValueError("images must be nonempty uint8 BGR arrays")
    if not np.isfinite(opacity) or not 0 <= opacity <= 1 or not np.isfinite(width_ratio) or not 0 < width_ratio <= 1:
        raise ValueError("opacity must be in [0,1], width_ratio in (0,1]")
    result = video_frame_bgr.copy()
    height, width = result.shape[:2]
    scale = min(width * width_ratio / radar_bgr.shape[1], height / radar_bgr.shape[0])
    w, h = max(1, min(width, round(radar_bgr.shape[1]*scale))), max(1, min(height, round(radar_bgr.shape[0]*scale)))
    radar = cv2.resize(radar_bgr, (w, h), interpolation=cv2.INTER_AREA)
    x, y = (width-w)//2, height-h
    result[y:y+h, x:x+w] = cv2.addWeighted(result[y:y+h, x:x+w], 1-opacity, radar, opacity, 0)
    return result


def read_video_fourcc(video_path: Path) -> str:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return ""
        code = int(capture.get(cv2.CAP_PROP_FOURCC))
        return "".join(chr((code >> (8 * idx)) & 0xFF) for idx in range(4)).strip("\x00").lower()
    finally:
        capture.release()


def ensure_h264_mp4(video_path: Path) -> Path:
    """Transcode MP4 to browser-compatible H.264 (yuv420p, +faststart) if not already H.264/AVC1."""
    path = Path(video_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if read_video_fourcc(path) in {"h264", "avc1"}:
        return path

    ffmpeg_exe: str | None = None
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = None
    if not ffmpeg_exe:
        ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg executable not found for H.264 transcoding")

    temp_out = path.with_name(f"h264-{uuid4()}.mp4")
    try:
        subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-i",
                str(path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(temp_out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        temp_out.replace(path)
        return path
    finally:
        temp_out.unlink(missing_ok=True)
