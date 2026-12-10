"""Download the Roboflow Universe microplastics dataset (YOLOv8 format, latest version) into data/raw/.

Needs ROBOFLOW_API_KEY in the environment (or in a .env file in the project root).

    python vision/download_dataset.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
WORKSPACE = "microplasticstrial"
PROJECT = "microplastics-detection-zve60"
FORMAT = "yolov8"


def api_key() -> str | None:
    key = os.environ.get("ROBOFLOW_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "ROBOFLOW_API_KEY":
                key = value.strip().strip('"').strip("'")
    return key or None


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Download a Roboflow Universe dataset (latest version)")
    ap.add_argument("--workspace", default=WORKSPACE)
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--format", default=FORMAT)
    ap.add_argument("--out", default=str(RAW_DIR), help="folder to unzip into (default data/raw)")
    args = ap.parse_args(argv)

    key = api_key()
    if not key:
        print("ROBOFLOW_API_KEY is not set (environment or .env).", file=sys.stderr)
        return 1
    from roboflow import Roboflow

    project = Roboflow(api_key=key).workspace(args.workspace).project(args.project)
    versions = project.versions()
    if not versions:
        print("project has no versions", file=sys.stderr)
        return 1
    latest = max(versions, key=lambda v: int(str(v.version).split("/")[-1]))
    number = int(str(latest.version).split("/")[-1])
    out = Path(args.out)
    print(f"downloading {args.workspace}/{args.project} version {number} as {args.format} -> {out}")
    out.mkdir(parents=True, exist_ok=True)
    dataset = latest.download(args.format, location=str(out), overwrite=True)
    print(f"done: {dataset.location}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
