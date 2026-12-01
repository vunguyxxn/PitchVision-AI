"""Launch the PitchVision FastAPI server via uvicorn."""
import argparse
from pathlib import Path
import sys

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.api import create_app
from scripts.seed_demo_jobs import seed_demo_jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PitchVision FastAPI backend server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--db-path",
        type=Path,
        default=ROOT / "outputs" / "app_workspace" / "pitchvision.db",
    )
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=ROOT / "outputs" / "app_workspace",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Idempotently seed the 5 completed PnLCalib demo matches before starting.",
    )
    args = parser.parse_args()

    if args.seed:
        seed_demo_jobs(db_path=args.db_path, workspace_dir=args.workspace_dir)

    app = create_app(db_path=args.db_path, workspace_dir=args.workspace_dir)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
