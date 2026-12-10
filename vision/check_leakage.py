"""Check whether a YOLO dataset's test split duplicates its train/valid images.

Two perceptual-hash checks:
  1. phash (64-bit) of the whole image, threshold --max-distance (default 8).
  2. phash (256-bit) of the lit microscope view only (the black surround is cropped away),
     which can tell different photos apart when (1) cannot.
For each, reports how many test images have a train/valid image within the threshold and how far
apart *different* test photos are (if they are as close as the "duplicates", the hash is too coarse).

Writes captures/leakage_check.json (read by results_summary.py).

    python vision/check_leakage.py
    python vision/check_leakage.py --dataset data/raw/hina-sediment --max-distance 8
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import date
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "raw" / "hina-sediment"
OUT = ROOT / "captures" / "leakage_check.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
VIEW_LEVEL, VIEW_INSET = 50, 40


def whole_hash(path: Path) -> imagehash.ImageHash:
    return imagehash.phash(Image.open(path))


def view_hash(path: Path) -> imagehash.ImageHash:
    """256-bit phash of the lit view, cropped VIEW_INSET px inside its bounding box."""
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(cv2.GaussianBlur(g, (5, 5), 0) > VIEW_LEVEL)
    if ys.size:
        y0, y1 = ys.min() + VIEW_INSET, ys.max() - VIEW_INSET
        x0, x1 = xs.min() + VIEW_INSET, xs.max() - VIEW_INSET
        if y1 > y0 and x1 > x0:
            g = g[y0:y1, x0:x1]
    return imagehash.phash(Image.fromarray(g), hash_size=16)


def split_images(dataset: Path, split: str) -> list[Path]:
    return sorted(p for p in (dataset / split / "images").glob("*") if p.suffix.lower() in IMAGE_EXTS)


def nearest_distances(test_hashes: list, ref_hashes: list) -> list[int]:
    return [int(min(t - r for r in ref_hashes)) for t in test_hashes]


def pairwise(hashes: list) -> list[int]:
    return [int(a - b) for a, b in itertools.combinations(hashes, 2)]


def check(dataset: Path, max_distance: int = 8, view_max_distance: int = 4) -> dict:
    test = split_images(dataset, "test")
    ref = split_images(dataset, "train") + split_images(dataset, "valid")
    if not test or not ref:
        raise FileNotFoundError(f"need test and train/valid images under {dataset}")
    result = {"dataset": str(dataset.relative_to(ROOT)) if dataset.is_relative_to(ROOT) else str(dataset),
              "date": date.today().isoformat(), "test_images": len(test), "train_valid_images": len(ref)}
    for name, fn, thr in (("phash64_whole", whole_hash, max_distance),
                          ("phash256_view", view_hash, view_max_distance)):
        th, rh = [fn(p) for p in test], [fn(p) for p in ref]
        near = nearest_distances(th, rh)
        pw = pairwise(th)
        result[name] = {
            "threshold": thr,
            "test_within_threshold": sum(d <= thr for d in near),
            "nearest_train_valid": {"min": min(near), "median": float(np.median(near)), "max": max(near)},
            "test_vs_test": {"min": min(pw), "median": float(np.median(pw)), "max": max(pw)},
        }
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--max-distance", type=int, default=8, help="64-bit phash threshold (default 8)")
    ap.add_argument("--view-max-distance", type=int, default=4, help="256-bit view phash threshold (default 4)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    try:
        r = check(Path(args.dataset), args.max_distance, args.view_max_distance)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    for name in ("phash64_whole", "phash256_view"):
        s = r[name]
        print(f"{name}: {s['test_within_threshold']}/{r['test_images']} test images within {s['threshold']} "
              f"of a train/valid image (nearest median {s['nearest_train_valid']['median']}); "
              f"different test photos are {s['test_vs_test']['min']}-{s['test_vs_test']['max']} apart "
              f"(median {s['test_vs_test']['median']})")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
