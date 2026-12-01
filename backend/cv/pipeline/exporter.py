"""Streaming JSONL frame exporter and run summary writer (stdlib only)."""
import json
from pathlib import Path
from typing import Any

from backend.cv.pipeline.schema import FrameRecord


def peak_memory(device: str | None) -> dict[str, int | None]:
    """Process peak working set (Windows) / RSS fallback and torch peak CUDA allocation."""
    import psutil

    info = psutil.Process().memory_info()
    result: dict[str, int | None] = {
        "peak_ram_bytes": getattr(info, "peak_wset", None) or info.rss,
        "peak_vram_bytes": None,
    }
    if device == "cuda":
        import torch

        result["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    return result


class JsonlFrameExporter:
    """Stream FrameRecord objects as one compact JSON object per line."""

    def __init__(self, output_dir: Path, filename: str = "frames.jsonl") -> None:
        self.output_dir = Path(output_dir)
        self.path = self.output_dir / filename
        self._handle = None
        self.count = 0

    def __enter__(self) -> "JsonlFrameExporter":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("w", encoding="utf-8", newline="\n")
        self.count = 0
        return self

    def write(self, record: FrameRecord) -> None:
        if self._handle is None:
            raise RuntimeError("JsonlFrameExporter must be used as a context manager")
        self._handle.write(json.dumps(record.to_dict(), separators=(",", ":")) + "\n")
        self.count += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


def write_run_summary(output_dir: Path, summary: dict[str, Any], filename: str = "run_summary.json") -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / filename
    target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return target
