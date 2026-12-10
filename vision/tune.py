"""Tune the OpenCV counter's settings against counted images and write vision/best_params.json.

Tries every combination in a small grid of settings (threshold block and offset, clean-up kernels,
minimum area, fibre rule) and keeps the one with the best score:

    score = weight x mean count agreement + (1 - weight) x mean fibre-count agreement

agreement = max(0, 1 - |detected - true| / true) x 100 per image, as in compare.py.

Honesty: the in-sample score is optimistic, because the settings were picked on the same images.
The script also reports a leave-one-image-out score (for each image, tune on the others, then score
that image), which is a fairer estimate. On the dataset images even that is optimistic, because
the dataset photographs the same few slides many times. Only photos the settings never saw
(data/own) give a real test.

    python vision/tune.py                                              # dataset images in data/demo
    python vision/tune.py --images data/own --truth data/own/ground_truth.csv
    python vision/tune.py --quick                                      # smaller grid

Use the result with:  python vision/hydroloop_counter.py --params vision/best_params.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydroloop_counter as hc  # noqa: E402
from compare import agreement  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo"
OUT = ROOT / "vision" / "best_params.json"

GRID = {
    "block": [21, 31, 41, 51],
    "c": [6, 8, 10, 12, 14],
    "open_px": [1, 3],
    "close_px": [3, 5],
    "min_area": [15, 30, 50],
    "fibre_shape": ["rect", "skeleton"],
    "fibre_aspect": [3.0, 4.0, 5.0],
}
QUICK_GRID = {
    "block": [31, 41],
    "c": [8, 10],
    "open_px": [3],
    "close_px": [3, 5],
    "min_area": [15, 30],
    "fibre_shape": ["rect", "skeleton"],
    "fibre_aspect": [4.0],
}
TOTAL_COLS = ("total_labels", "total")
FIBRE_COLS = ("fibre_labels", "fibres")


# --------------------------------------------------------------------------- data

def rel(path: Path) -> str:
    """Path relative to the project when inside it (no personal folders in saved files)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def read_truth(truth_csv: Path, images_dir: Path) -> list[dict]:
    """Rows {file, total, fibres} for photos that exist; skips EXAMPLE_ rows with a warning."""
    with truth_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    tcol = next((c for c in TOTAL_COLS if c in rows[0]), None)
    fcol = next((c for c in FIBRE_COLS if c in rows[0]), None)
    if tcol is None or fcol is None:
        raise ValueError(f"{truth_csv} needs a total column {TOTAL_COLS} and a fibre column {FIBRE_COLS}")
    out = []
    for r in rows:
        name = (r.get("filename") or "").strip()
        if not name or name.startswith("EXAMPLE_"):
            continue
        path = images_dir / name
        if not path.exists():
            print(f"warning: {name} is in {truth_csv.name} but not in {images_dir}; skipped", file=sys.stderr)
            continue
        out.append({"file": path, "total": int(r[tcol]), "fibres": int(r[fcol])})
    return out


# --------------------------------------------------------------------------- scoring

def measure(images: list[np.ndarray], grid: dict, mode: str = "bright") -> tuple[list[hc.Params], np.ndarray]:
    """Counts for every setting combination: (configs, array[config, image, (total, fibres)]).

    Masks depend only on block/c/open/close, and each particle's area and fibre aspect only on the
    mask and fibre_shape, so those are computed once and the rest is counting.
    """
    names = list(grid)
    configs = [hc.Params(**dict(zip(names, combo))) for combo in itertools.product(*grid.values())]
    counts = np.zeros((len(configs), len(images), 2), np.int32)
    cache: dict[tuple, list[list[tuple[float, float]]]] = {}
    for ci, p in enumerate(configs):
        key = (p.block, p.c, p.open_px, p.close_px, p.fibre_shape, p.fibre_uniform)
        if key not in cache:
            per_image = []
            for img in images:
                mask = hc.make_mask(img, mode, True, p)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                parts = []
                for c in contours:
                    area = cv2.contourArea(c)
                    if area >= min(grid["min_area"]) and area <= p.max_area:
                        parts.append((area, hc.classify(c, p, gray if p.fibre_shape == "skeleton" else None)["aspect"]))
                per_image.append(parts)
            cache[key] = per_image
        for ii, parts in enumerate(cache[key]):
            kept = [a for area, a in parts if area >= p.min_area]
            counts[ci, ii] = (len(kept), sum(a >= p.fibre_aspect for a in kept))
    return configs, counts


def image_scores(counts: np.ndarray, truth: list[dict], weight: float) -> dict[str, np.ndarray]:
    """Per config and image: count agreement, fibre agreement, abs error and the combined score."""
    tot = np.array([[agreement(t["total"], int(c[i, 0])) for i, t in enumerate(truth)] for c in counts])
    fib = np.array([[agreement(t["fibres"], int(c[i, 1])) for i, t in enumerate(truth)] for c in counts])
    err = np.abs(counts[:, :, 0] - np.array([t["total"] for t in truth])[None, :])
    return {"count": tot, "fibre": fib, "abs_err": err, "score": weight * tot + (1 - weight) * fib}


def summary(s: dict[str, np.ndarray], ci: int, cols=None) -> dict:
    cols = slice(None) if cols is None else cols
    return {"count_agreement_pct": round(float(s["count"][ci, cols].mean()), 1),
            "fibre_count_agreement_pct": round(float(s["fibre"][ci, cols].mean()), 1),
            "mae": round(float(s["abs_err"][ci, cols].mean()), 2),
            "score": round(float(s["score"][ci, cols].mean()), 1)}


def best_config(score: np.ndarray, cols=None) -> int:
    """Index of the best config (first one wins ties, so the grid order breaks ties)."""
    cols = slice(None) if cols is None else cols
    return int(np.argmax(score[:, cols].mean(axis=1)))


def leave_one_out(s: dict[str, np.ndarray]) -> dict:
    """Tune on all images but one, score the one left out; average over images."""
    n = s["score"].shape[1]
    if n < 2:
        return {"count_agreement_pct": None, "fibre_count_agreement_pct": None, "mae": None, "score": None}
    picks = [best_config(s["score"], [j for j in range(n) if j != i]) for i in range(n)]
    return {"count_agreement_pct": round(float(np.mean([s["count"][c, i] for i, c in enumerate(picks)])), 1),
            "fibre_count_agreement_pct": round(float(np.mean([s["fibre"][c, i] for i, c in enumerate(picks)])), 1),
            "mae": round(float(np.mean([s["abs_err"][c, i] for i, c in enumerate(picks)])), 2),
            "score": round(float(np.mean([s["score"][c, i] for i, c in enumerate(picks)])), 1)}


def with_defaults_first(grid: dict) -> dict:
    """Put each v0 default first in its list, so ties go to the v0 settings."""
    out = {}
    for k, values in grid.items():
        d = getattr(hc.DEFAULT_PARAMS, k)
        out[k] = ([d] + [v for v in values if v != d]) if d in values else list(values)
    return out


def tune(truth: list[dict], grid: dict, weight: float = 0.5, mode: str = "bright") -> dict:
    images = [hc.read_image(t["file"]) for t in truth]
    grid = with_defaults_first(grid)
    configs, counts = measure(images, grid, mode)
    s = image_scores(counts, truth, weight)
    best = best_config(s["score"])
    defaults = [i for i, p in enumerate(configs) if p == replace(hc.DEFAULT_PARAMS)]
    return {
        "params": hc.params_dict(configs[best]),
        "in_sample": summary(s, best),
        "leave_one_out": leave_one_out(s),
        "v0_defaults": summary(s, defaults[0]) if defaults else None,
        "configs_tried": len(configs),
        "per_image": [{"image": t["file"].name, "true": t["total"], "true_fibres": t["fibres"],
                       "count": int(counts[best, i, 0]), "fibres": int(counts[best, i, 1])}
                      for i, t in enumerate(truth)],
    }


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", default=str(DEMO_DIR), help="folder with the images")
    ap.add_argument("--truth", default=None, help="CSV with filename + total + fibre counts "
                                                  "(default: <images>/ground_truth.csv)")
    ap.add_argument("--weight", type=float, default=0.5, help="share of the score from count agreement (0-1)")
    ap.add_argument("--mode", choices=["bright", "fluor"], default="bright")
    ap.add_argument("--quick", action="store_true", help="small grid (for a quick check)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    if not 0 <= args.weight <= 1:
        print("error: --weight must be between 0 and 1", file=sys.stderr)
        return 2

    images_dir = Path(args.images)
    truth_csv = Path(args.truth) if args.truth else images_dir / "ground_truth.csv"
    if not truth_csv.exists():
        print(f"error: {truth_csv} not found", file=sys.stderr)
        return 1
    try:
        truth = read_truth(truth_csv, images_dir)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if len(truth) < 2:
        print(f"error: need at least 2 counted images, found {len(truth)}", file=sys.stderr)
        return 1

    grid = QUICK_GRID if args.quick else GRID
    print(f"tuning on {len(truth)} images in {rel(images_dir)} ({np.prod([len(v) for v in grid.values()])} settings)...")
    r = tune(truth, grid, args.weight, args.mode)
    held_out = images_dir.resolve() == (ROOT / "data" / "own").resolve()
    result = {
        "params": r["params"],
        "tuned_on": f"{rel(images_dir)} ({len(truth)} images, {'own photos' if held_out else 'dataset images - not held-out'})",
        "objective": f"{args.weight} x count agreement + {round(1 - args.weight, 2)} x fibre-count agreement",
        "score_in_sample": r["in_sample"],
        "score_leave_one_out": r["leave_one_out"],
        "v0_defaults_score": r["v0_defaults"],
        "configs_tried": r["configs_tried"],
        "mode": args.mode,
        "date": date.today().isoformat(),
        "note": ("In-sample scores are optimistic (settings picked on these images). Leave-one-out is fairer "
                 "but still optimistic on the dataset (repeated slides). Fibre-count agreement also overstates "
                 "fibre detection: a fibre broken into pieces can make up for a missed one, so check fibres "
                 "particle by particle (compare_methods.py --params). Quote only held-out results."),
        "per_image": r["per_image"],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    changed = {k: v for k, v in r["params"].items() if v != getattr(hc.DEFAULT_PARAMS, k)}
    print("best settings:", ", ".join(f"{k}={v}" for k, v in changed.items()) or "the v0 defaults")
    print(f"{'':22}{'count agree':>12}{'fibre agree':>13}{'MAE':>7}")
    for label, s in (("v0 defaults", r["v0_defaults"]), ("tuned (in-sample)", r["in_sample"]),
                     ("tuned (leave-one-out)", r["leave_one_out"])):
        if s and s["score"] is not None:
            print(f"{label:22}{s['count_agreement_pct']:>11}%{s['fibre_count_agreement_pct']:>12}%{s['mae']:>7}")
    print(f"\nwrote {rel(out)}\nuse it with: python vision/hydroloop_counter.py --params {rel(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
