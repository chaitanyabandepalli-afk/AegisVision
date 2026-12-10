from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def run_python(script: str, extra_args: list[str] | None = None) -> int:
    command = [sys.executable, str(ROOT / script)]
    if extra_args:
        command.extend(extra_args)
    return subprocess.call(command, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(prog="aegisvision")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate-dataset")
    subparsers.add_parser("build-manifest")

    train = subparsers.add_parser("train")
    train.add_argument("--model", choices=["hog", "pixel", "resnet18_feature"], default="resnet18_feature")
    train.add_argument("--seeds", type=int, nargs="+")

    subparsers.add_parser("robustness")

    serve = subparsers.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    subparsers.add_parser("test")
    args = parser.parse_args()

    if args.command == "validate-dataset":
        raise SystemExit(run_python("src/models/build_unified_dataset_manifest.py"))
    if args.command == "build-manifest":
        raise SystemExit(run_python("src/models/build_unified_dataset_manifest.py"))
    if args.command == "train":
        extra = ["--model", args.model]
        if args.seeds:
            extra.extend(["--seeds", *(str(seed) for seed in args.seeds)])
        raise SystemExit(run_python("src/models/train_reproducible_pipeline.py", extra))
    if args.command == "robustness":
        raise SystemExit(run_python("src/models/evaluate_robustness.py"))
    if args.command == "serve":
        from uvicorn import run

        run("app.backend.main:app", host=args.host, port=args.port)
        raise SystemExit(0)
    if args.command == "test":
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT))


if __name__ == "__main__":
    main()
