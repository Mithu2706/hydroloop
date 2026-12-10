"""Held-out comparison: run every method on our own photos and compare with the hand counts.

Reads data/own/ground_truth.csv (filename,total,fibres,fragments,notes; see data/own/README.md),
skips the EXAMPLE_ row and rows whose photo is missing, then runs:

    OpenCV   the counter with the v0 settings (the published method)
    Tuned    the counter with vision/best_params.json, if it exists (--params to choose, --no-tuned to skip)
    YOLO     models/best.pt or best.onnx, if present (--no-yolo to skip)

Outputs
    captures/own_comparison.csv       one row per photo (read by results_summary.py)
    captures/own_comparison.json      which settings/model each method used
    captures/own/<method>/<photo>.png annotated images
    captures/video/own_<photo>.png    side-by-side image per photo (1920 px wide, for the video)
    captures/RESULTS_SUMMARY.md       regenerated with a "Held-out: our own samples" section

Per photo and method: count, count agreement % (as in compare.py), fibres and fragments, and a
count-based fibre recall: min(detected fibres, hand-counted fibres). The photos have no boxes, so
fibre recall here cannot check that the detected fibres are the right particles.

    python vision/compare_own.py
    python vision/compare_own.py --no-yolo --params vision/best_params.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydroloop_counter as hc  # noqa: E402
from compare import agreement  # noqa: E402
from tune import read_truth, rel  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OWN_DIR = ROOT / "data" / "own"
CAPTURES = ROOT / "captures"
OUT_CSV = CAPTURES / "own_comparison.csv"
OUT_META = CAPTURES / "own_comparison.json"
BEST_PARAMS = ROOT / "vision" / "best_params.json"
PANEL_W = 1920


# --------------------------------------------------------------------------- methods

def opencv_runner(params: hc.Params):
    def run(image: np.ndarray) -> dict:
        result, annotated = hc.analyse(image, "bright", params=params)
        return {"count": result["count"], "fibres": result["fibres"], "annotated": annotated}
    return run


def yolo_runner(detector):
    def run(image: np.ndarray) -> dict:
        result, annotated = detector.detect(image)
        fibres = result["kinds"]["fibre"]
        return {"count": result["total"], "fibres": fibres, "annotated": annotated}
    return run


# --------------------------------------------------------------------------- results

def score_row(truth: dict, name: str, res: dict) -> dict:
    return {
        f"{name}_count": res["count"],
        f"{name}_agreement_pct": round(agreement(truth["total"], res["count"]), 1),
        f"{name}_fibres": res["fibres"],
        f"{name}_fragments": res["count"] - res["fibres"],
        f"{name}_fibres_found": min(res["fibres"], truth["fibres"]),
    }


def summarize(rows: list[dict], methods: list[str]) -> dict[str, dict]:
    fib = sum(int(r["fibres"]) for r in rows)
    out = {}
    for m in methods:
        out[m] = {
            "mean_agreement_pct": round(sum(r[f"{m}_agreement_pct"] for r in rows) / len(rows), 1),
            "mae": round(sum(abs(r[f"{m}_count"] - r["total"]) for r in rows) / len(rows), 2),
            "fibre_recall_pct": round(100 * sum(r[f"{m}_fibres_found"] for r in rows) / fib, 1) if fib else None,
            "over_counts": sum(r[f"{m}_count"] > r["total"] for r in rows),
        }
    return out


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize to fit inside width x height, keeping the aspect ratio, centred on black."""
    h, w = image.shape[:2]
    s = min(width / w, height / h)
    small = cv2.resize(image, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((height, width, 3), np.uint8)
    y, x = (height - small.shape[0]) // 2, (width - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def side_by_side(title: str, panels: list[tuple[str, np.ndarray]], width: int = PANEL_W) -> np.ndarray:
    """One 16:9 image: a title bar, then the annotated panels next to each other, each with a label."""
    height = width * 9 // 16
    bar, label_h = 70, 50
    pw = width // len(panels)
    canvas = np.full((height, width, 3), 20, np.uint8)
    cv2.putText(canvas, title, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    for i, (label, img) in enumerate(panels):
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        x = i * pw
        cv2.putText(canvas, label, (x + 20, bar + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        canvas[bar + label_h:height - 10, x + 10:x + pw - 10] = fit(img, pw - 20, height - bar - label_h - 10)
    return canvas


def compare(truth: list[dict], methods: dict, out_dir: Path, video_dir: Path) -> list[dict]:
    rows = []
    for t in truth:
        image = hc.read_image(t["file"])
        row = {"image": t["file"].name, "total": t["total"], "fibres": t["fibres"],
               "fragments": t["total"] - t["fibres"]}
        panels = []
        for name, run in methods.items():
            res = run(image)
            row.update(score_row(t, name, res))
            hc.write_image(out_dir / name.lower() / f"{t['file'].stem}.png", res["annotated"])
            panels.append((f"{name}: {res['count']} ({res['fibres']} fibres)", res["annotated"]))
        title = f"Our photo {t['file'].name} - hand count {t['total']} ({t['fibres']} fibres)"
        hc.write_image(video_dir / f"own_{t['file'].stem}.png", side_by_side(title, panels))
        rows.append(row)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(rows: list[dict], methods: list[str], summary: dict) -> None:
    print(f"{'photo':<18}{'hand':>6}" + "".join(f"{m:>9}" for m in methods) + f"{'fibres':>8}"
          + "".join(f"{m[:6] + ' fib':>11}" for m in methods))
    for r in rows:
        print(f"{r['image'][:17]:<18}{r['total']:>6}" + "".join(f"{r[f'{m}_count']:>9}" for m in methods)
              + f"{r['fibres']:>8}" + "".join(f"{r[f'{m}_fibres']:>11}" for m in methods))
    print()
    for m in methods:
        s = summary[m]
        print(f"{m:<7} mean agreement {s['mean_agreement_pct']:5.1f}%   MAE {s['mae']:5.2f}   "
              f"fibre recall (count-based) {s['fibre_recall_pct']}%   over-counts {s['over_counts']}/{len(rows)}")


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", default=str(OWN_DIR))
    ap.add_argument("--truth", default=None, help="default: <images>/ground_truth.csv")
    ap.add_argument("--params", default=None, help=f"settings for the Tuned column (default {rel(BEST_PARAMS)} if it exists)")
    ap.add_argument("--no-tuned", action="store_true", help="skip the Tuned column")
    ap.add_argument("--no-yolo", action="store_true", help="skip YOLO")
    ap.add_argument("--model", default=None, help="YOLO model (default models/best.pt, then .onnx)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--captures", default=str(CAPTURES), help="output folder (default captures/)")
    ap.add_argument("--no-summary", action="store_true", help="don't regenerate RESULTS_SUMMARY.md")
    args = ap.parse_args(argv)

    images_dir = Path(args.images)
    truth_csv = Path(args.truth) if args.truth else images_dir / "ground_truth.csv"
    if not truth_csv.exists():
        print(f"error: {truth_csv} not found", file=sys.stderr)
        return 1
    truth = read_truth(truth_csv, images_dir)
    if not truth:
        print(f"no photos to compare yet: add photos and hand counts to {rel(images_dir)} "
              "(see data/own/README.md) and delete the EXAMPLE_ row", file=sys.stderr)
        return 1

    methods = {"OpenCV": opencv_runner(hc.DEFAULT_PARAMS)}
    meta = {"OpenCV": "v0 settings (the published method)"}
    params_file = Path(args.params) if args.params else BEST_PARAMS
    if not args.no_tuned and (args.params or params_file.exists()):
        try:
            tuned = hc.load_params(params_file)
        except (FileNotFoundError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        tuned_on = json.loads(params_file.read_text(encoding="utf-8")).get("tuned_on", "unknown")
        methods["Tuned"] = opencv_runner(tuned)
        meta["Tuned"] = f"settings from {rel(params_file)}, tuned on {tuned_on}"
        meta["Tuned_in_sample"] = "own photos" in tuned_on
    if not args.no_yolo:
        from yolo_detect import YoloDetector
        try:
            detector = YoloDetector(args.model, conf=args.conf)
            methods["YOLO"] = yolo_runner(detector)
            meta["YOLO"] = f"{rel(detector.path)}, confidence >= {args.conf}"
        except (FileNotFoundError, ImportError) as e:
            print(f"warning: YOLO skipped: {e}", file=sys.stderr)

    captures = Path(args.captures)
    rows = compare(truth, methods, captures / "own", captures / "video")
    names = list(methods)
    summary = summarize(rows, names)
    print_table(rows, names, summary)
    out_csv, out_meta = captures / OUT_CSV.name, captures / OUT_META.name
    write_csv(rows, out_csv)
    out_meta.write_text(json.dumps({"methods": meta, "photos": len(rows), "summary": summary}, indent=2) + "\n",
                        encoding="utf-8")
    print(f"\nwrote {rel(out_csv)}, {rel(out_meta)}, annotated images in {rel(captures / 'own')}, "
          f"side-by-sides in {rel(captures / 'video')}/own_*.png")
    if meta.get("Tuned_in_sample"):
        print("note: the Tuned settings were tuned on these photos, so its numbers are in-sample, not held-out")
    if not args.no_summary:
        import results_summary
        results_summary.main(["--own", str(out_csv), "--own-meta", str(out_meta),
                              "--out", str(captures / "RESULTS_SUMMARY.md"),
                              "--demo", str(captures / "method_comparison.csv"),
                              "--leak", str(captures / "leakage_check.json")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
