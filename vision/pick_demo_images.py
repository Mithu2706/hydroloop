"""Pick the clearest labelled images from a YOLOv8 dataset for demos.

Rules
-----
1. 5-40 labelled objects per image.
2. A mix: at least one fibre label and at least one fragment label.
3. Only from the splits given by --splits (default valid,test). Roboflow applies its
   augmentations (flips, rotation, crops, speckle noise) to the train split only, so
   valid/test hold the untouched original photos.
4. Ranked by resolution (largest first), then sharpness (variance of the Laplacian inside
   the lit microscope view, after a 3x3 median filter; higher = crisper focus), then how
   balanced the fibre/fragment mix is.
5. At most one image per original photo (augmented copies are named <original>.rf.<hash>.jpg).

Class names are matched by prefix: fib* -> fibre, frag* -> fragment, film* -> film,
bead*/pall*/pell* -> bead (pellets).

The chosen images are copied to data/demo/ and data/demo/ground_truth.csv is written with
filename, total_labels, fibre_labels, fragment_labels, bead_labels, film_labels
(total_labels counts every class).

    python vision/pick_demo_images.py                                   # Hina sediment, top 10
    python vision/pick_demo_images.py --dataset data/raw/zve60 -n 15
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "data" / "raw" / "hina-sediment"
DEMO_DIR = ROOT / "data" / "demo"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
KINDS = ["fibre", "fragment", "bead", "film"]
GT_COLUMNS = ["filename", "total_labels", "fibre_labels", "fragment_labels", "bead_labels", "film_labels"]
PREFIXES = {"fib": "fibre", "frag": "fragment", "film": "film", "bead": "bead", "pall": "bead", "pell": "bead"}


def class_kinds(data_yaml: Path) -> dict[int, str]:
    """Map class id -> 'fibre'/'fragment'/'bead'/'film' (or 'other')."""
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):  # {0: 'fiber', ...}
        names = [names[k] for k in sorted(names)]
    kinds = {}
    for i, name in enumerate(names):
        n = name.lower()
        kinds[i] = next((kind for pre, kind in PREFIXES.items() if n.startswith(pre)), "other")
    return kinds


def count_labels(label_file: Path, kinds: dict[int, str]) -> dict[str, int]:
    counts = {k: 0 for k in KINDS} | {"other": 0, "total": 0}
    if label_file.exists():
        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if parts:
                counts["total"] += 1
                counts[kinds.get(int(float(parts[0])), "other")] += 1
    return counts


def source_key(img_path: Path) -> str:
    """Original photo a Roboflow export file came from ('IMG_1_jpg.rf.abc.jpg' -> 'IMG_1_jpg')."""
    return img_path.name.split(".rf.")[0]


VIEW_LEVEL = 60  # grey level separating the lit microscope view from the black surround


def sharpness(image: np.ndarray) -> float:
    """Variance of the Laplacian of the median-filtered image, measured only inside the lit
    view (eroded so the view's edge doesn't count). Higher = crisper focus."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 3)
    lit = (med > VIEW_LEVEL).astype(np.uint8)
    view = cv2.erode(lit, np.ones((31, 31), np.uint8)).astype(bool)
    if not view.any():
        view = np.ones_like(gray, bool)
    return float(cv2.Laplacian(med, cv2.CV_64F)[view].var())


def candidates(dataset: Path, min_labels: int, max_labels: int, splits: list[str]) -> list[dict]:
    kinds = class_kinds(dataset / "data.yaml")
    found = []
    for img_path in sorted(dataset.glob("*/images/*")):
        if img_path.suffix.lower() not in IMAGE_EXTS or img_path.parent.parent.name not in splits:
            continue
        label_file = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        c = count_labels(label_file, kinds)
        if not (min_labels <= c["total"] <= max_labels and c["fibre"] >= 1 and c["fragment"] >= 1):
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        found.append({
            "path": img_path, "split": img_path.parent.parent.name, **c,
            "pixels": h * w, "size": f"{w}x{h}", "sharpness": sharpness(image),
            "balance": min(c["fibre"], c["fragment"]) / max(c["fibre"], c["fragment"]),
        })
    found.sort(key=lambda r: (r["pixels"], r["sharpness"], r["balance"]), reverse=True)
    return found


def pick(pool: list[dict], n: int) -> list[dict]:
    """Best-ranked image per original photo, up to n."""
    chosen, seen = [], set()
    for r in pool:
        key = source_key(r["path"])
        if key not in seen:
            seen.add(key)
            chosen.append(r)
        if len(chosen) == n:
            break
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-n", type=int, default=10, help="number of images to pick (default 10)")
    ap.add_argument("--min-labels", type=int, default=5)
    ap.add_argument("--max-labels", type=int, default=40)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET), help="folder containing data.yaml")
    ap.add_argument("--out", default=str(DEMO_DIR))
    ap.add_argument("--splits", default="valid,test",
                    help="comma-separated dataset splits to pick from (default valid,test = originals)")
    args = ap.parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    dataset, out = Path(args.dataset), Path(args.out)
    if not (dataset / "data.yaml").exists():
        print(f"no data.yaml in {dataset}; download the dataset first", file=sys.stderr)
        return 1
    pool = candidates(dataset, args.min_labels, args.max_labels, splits)
    originals = len({source_key(r["path"]) for r in pool})
    print(f"{len(pool)} images in {'/'.join(splits)} match ({args.min_labels}-{args.max_labels} labels, "
          f"fibres + fragments) from {originals} original photos")
    chosen = pick(pool, args.n)
    if len(chosen) < args.n:
        print(f"warning: only {len(chosen)} images qualify", file=sys.stderr)

    out.mkdir(parents=True, exist_ok=True)
    with (out / "ground_truth.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(GT_COLUMNS)
        for r in chosen:
            shutil.copy2(r["path"], out / r["path"].name)
            w.writerow([r["path"].name, r["total"], r["fibre"], r["fragment"], r["bead"], r["film"]])
            print(f"  {r['path'].name[:48]:48s} {r['split']:5s} {r['size']:>9s} "
                  f"sharp {r['sharpness']:7.1f}  labels {r['total']:2d} "
                  f"(fib {r['fibre']}, frag {r['fragment']}, bead {r['bead']}, film {r['film']})")
    print(f"wrote {out / 'ground_truth.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
