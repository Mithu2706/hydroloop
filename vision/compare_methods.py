"""Compare the OpenCV counter and the YOLO model on the demo images.

For every image in data/demo/ground_truth.csv, runs both methods and reports:
    labels        number of labelled objects (all classes)
    OpenCV/YOLO   detected count per method
    agreement     max(0, 1 - |detected - labels| / labels) * 100, per method
    fibre recall  share of labelled fibres matched by a detection the method classed as fibre.
                  A labelled fibre is matched when a detection's box centre lies inside the
                  fibre's label box (+5 px margin). "found as any type" ignores the class.

Label boxes are read from the dataset's YOLO label files (default data/raw/hina-sediment).

Outputs: a printed table, captures/method_comparison.csv, and a grouped bar chart at
captures/video/method_comparison.png (1920x1080, for the demo video).

    python vision/compare_methods.py
    python vision/compare_methods.py --model models/best.onnx --conf 0.4
    python vision/compare_methods.py --params vision/best_params.json   # adds a "Tuned" OpenCV column
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydroloop_counter as hc  # noqa: E402
from compare import agreement  # noqa: E402
from pick_demo_images import class_kinds  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo"
TRUTH_CSV = DEMO_DIR / "ground_truth.csv"
LABELS_ROOT = ROOT / "data" / "raw" / "hina-sediment"
OUT_CSV = ROOT / "captures" / "method_comparison.csv"
CHART = ROOT / "captures" / "video" / "method_comparison.png"
MATCH_MARGIN = 5  # px

# Chart colours: validated categorical slots 1-2 (blue, orange); ground truth in neutral grey.
COLOURS = {"Labels": "#a3a3a3", "OpenCV": "#257de0", "YOLO": "#f47230"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
Method = Callable[[np.ndarray], dict]    # image -> {"total": int, "boxes": [(kind, Box), ...]}


# --------------------------------------------------------------------------- methods

def opencv_method(image: np.ndarray, params: hc.Params | None = None) -> dict:
    particles, _ = hc.detect(image, params=params)
    boxes = []
    for p in particles:
        x, y, w, h = cv2.boundingRect(p["contour"])
        boxes.append((p["kind"], (x, y, x + w, y + h)))
    return {"total": len(particles), "boxes": boxes}


def yolo_method(detector) -> Method:
    def run(image: np.ndarray) -> dict:
        result, _ = detector.detect(image)
        return {"total": result["total"],
                "boxes": [(d["kind"], tuple(d["box"])) for d in result["detections"]]}
    return run


# --------------------------------------------------------------------------- matching

def load_label_boxes(label_file: Path, kinds: dict[int, str], width: int, height: int) -> list[tuple[str, Box]]:
    """YOLO label file (class cx cy w h, normalised) -> [(kind, pixel box)]."""
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        out.append((kinds.get(cid, "other"),
                    ((cx - bw / 2) * width, (cy - bh / 2) * height,
                     (cx + bw / 2) * width, (cy + bh / 2) * height)))
    return out


def centre_inside(det: Box, target: Box, margin: float = MATCH_MARGIN) -> bool:
    cx, cy = (det[0] + det[2]) / 2, (det[1] + det[3]) / 2
    return (target[0] - margin <= cx <= target[2] + margin and
            target[1] - margin <= cy <= target[3] + margin)


def fibre_matches(true_boxes: list[tuple[str, Box]], det_boxes: list[tuple[str, Box]]) -> tuple[int, int, int]:
    """Return (labelled fibres, matched by a fibre detection, matched by any detection)."""
    fibres = [b for k, b in true_boxes if k == "fibre"]
    as_fibre = sum(any(k == "fibre" and centre_inside(d, f) for k, d in det_boxes) for f in fibres)
    as_any = sum(any(centre_inside(d, f) for _, d in det_boxes) for f in fibres)
    return len(fibres), as_fibre, as_any


def find_label_file(labels_root: Path, image_name: str) -> Path:
    stem = Path(image_name).stem
    hits = list(labels_root.glob(f"*/labels/{stem}.txt"))
    return hits[0] if hits else labels_root / "missing" / f"{stem}.txt"


# --------------------------------------------------------------------------- comparison

def compare_images(truth_rows: list[dict], demo_dir: Path, labels_root: Path,
                   methods: dict[str, Method]) -> list[dict]:
    kinds = class_kinds(labels_root / "data.yaml")
    rows = []
    for t in truth_rows:
        img_path = demo_dir / t["filename"]
        image = hc.read_image(img_path)
        h, w = image.shape[:2]
        true_boxes = load_label_boxes(find_label_file(labels_root, t["filename"]), kinds, w, h)
        labels = int(t["total_labels"])
        row = {"image": t["filename"], "labels": labels}
        for name, method in methods.items():
            res = method(image)
            n_fib, as_fib, as_any = fibre_matches(true_boxes, res["boxes"])
            row.update({
                f"{name}_count": res["total"],
                f"{name}_agreement_pct": round(agreement(labels, res["total"]), 1),
                f"{name}_fibres_found": as_fib,
                f"{name}_fibres_found_any": as_any,
            })
            row["true_fibres"] = n_fib
        rows.append(row)
    return rows


def summarize(rows: list[dict], methods: list[str]) -> dict[str, dict]:
    n_fib = sum(r["true_fibres"] for r in rows)
    out = {}
    for m in methods:
        out[m] = {
            "mean_agreement_pct": round(sum(r[f"{m}_agreement_pct"] for r in rows) / len(rows), 1),
            "mae": round(sum(abs(r[f"{m}_count"] - r["labels"]) for r in rows) / len(rows), 2),
            "fibre_recall_pct": round(100 * sum(r[f"{m}_fibres_found"] for r in rows) / n_fib, 1) if n_fib else None,
            "fibre_found_any_pct": round(100 * sum(r[f"{m}_fibres_found_any"] for r in rows) / n_fib, 1) if n_fib else None,
        }
    return out


def short_name(image: str) -> str:
    return image.split("_png")[0].split(".rf.")[0].split("_jpg")[0]


def print_table(rows: list[dict], methods: list[str], summary: dict) -> None:
    head = f"{'image':<10}{'labels':>7}" + "".join(f"{m + ' count':>13}" for m in methods) \
        + "".join(f"{m + ' agree':>13}" for m in methods) + f"{'fibres':>8}" \
        + "".join(f"{m + ' fib':>11}" for m in methods)
    print(head)
    for r in rows:
        line = f"{short_name(r['image']):<10}{r['labels']:>7}"
        line += "".join(f"{r[f'{m}_count']:>13}" for m in methods)
        line += "".join(f"{r[f'{m}_agreement_pct']:>12.1f}%" for m in methods)
        line += f"{r['true_fibres']:>8}"
        line += "".join(f"{r[f'{m}_fibres_found']:>11}" for m in methods)
        print(line)
    print()
    for m in methods:
        s = summary[m]
        print(f"{m:<7} mean agreement {s['mean_agreement_pct']:5.1f}%   MAE {s['mae']:5.2f}   "
              f"fibre recall {s['fibre_recall_pct']}% (found as any type: {s['fibre_found_any_pct']}%)")


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- chart

def plot(rows: list[dict], methods: list[str], summary: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = ["Labels"] + methods
    values = {"Labels": [r["labels"] for r in rows], **{m: [r[f"{m}_count"] for r in rows] for m in methods}}
    x = np.arange(len(rows))
    width = 0.8 / len(series)

    fig, ax = plt.subplots(figsize=(10, 5.625), dpi=192)
    fig.patch.set_facecolor("white")
    for i, s in enumerate(series):
        pos = x + (i - (len(series) - 1) / 2) * width
        bars = ax.bar(pos, values[s], width, color=COLOURS.get(s, "#6a4ce2"), label=s,
                      edgecolor="white", linewidth=1.5, zorder=3)
        ax.bar_label(bars, labels=[str(v) for v in values[s]], padding=2, fontsize=7, color=TEXT_2)

    ax.set_xticks(x, [short_name(r["image"]) for r in rows], fontsize=9, color=TEXT)
    ax.set_xlabel("Demo image", fontsize=9, color=TEXT_2)
    ax.set_ylabel("Particles per image", fontsize=9, color=TEXT_2)
    ax.tick_params(axis="y", labelsize=8, colors=TEXT_2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.set_ylim(0, max(max(v) for v in values.values()) * 1.1 + 1)
    ax.legend(ncol=len(series), loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9,
              labelcolor=TEXT, borderaxespad=0.2)

    fig.suptitle("Particles per demo image: labels vs OpenCV vs YOLO", x=0.06, y=0.97, ha="left",
                 fontsize=14, fontweight="bold", color=TEXT)
    stats = "   ·   ".join(
        f"{m}: agreement {summary[m]['mean_agreement_pct']:.0f}%, fibre recall {summary[m]['fibre_recall_pct']:.0f}%"
        for m in methods)
    fig.text(0.06, 0.905, stats, ha="left", fontsize=10, color=TEXT_2)
    fig.text(0.06, 0.02,
             "Labels: Microplastics Detection Sediment (Hina, Roboflow Universe, CC BY 4.0), all 4 classes. "
             "Demo images are from the dataset's valid/test splits.\n"
             "Fibre recall = labelled fibres with a fibre-class detection centred inside their box. "
             "Agreement = max(0, 1 − |detected − labels| / labels).",
             ha="left", va="bottom", fontsize=7, color=TEXT_2)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.17)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=192, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- CLI

def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compare the OpenCV counter and YOLO on the demo images")
    ap.add_argument("--demo", default=str(DEMO_DIR))
    ap.add_argument("--truth", default=str(TRUTH_CSV))
    ap.add_argument("--labels-root", default=str(LABELS_ROOT), help="dataset folder with data.yaml and */labels")
    ap.add_argument("--model", default=None, help="best.pt or best.onnx (default: models/best.pt, then .onnx)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--params", default=None,
                    help="also run OpenCV with these settings (e.g. vision/best_params.json) as 'Tuned'")
    ap.add_argument("--out", default=str(OUT_CSV))
    ap.add_argument("--chart", default=str(CHART))
    args = ap.parse_args(argv)

    from yolo_detect import YoloDetector

    try:
        detector = YoloDetector(args.model, conf=args.conf)
    except (FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not (Path(args.labels_root) / "data.yaml").exists():
        print(f"error: no data.yaml in {args.labels_root}", file=sys.stderr)
        return 1

    methods = {"OpenCV": opencv_method, "YOLO": yolo_method(detector)}
    if args.params:
        try:
            tuned = hc.load_params(args.params)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        methods["Tuned"] = lambda image: opencv_method(image, tuned)
    rows = compare_images(read_csv(Path(args.truth)), Path(args.demo), Path(args.labels_root), methods)
    if not rows:
        print("error: no images in ground_truth.csv", file=sys.stderr)
        return 1
    summary = summarize(rows, list(methods))
    print_table(rows, list(methods), summary)
    write_csv(rows, Path(args.out))
    chart = plot(rows, list(methods), summary, Path(args.chart))
    print(f"\nwrote {args.out}\nwrote {chart}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
