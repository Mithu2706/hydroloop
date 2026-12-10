"""Build the HydroLoop results table and captures/RESULTS_SUMMARY.md.

Reads:
    captures/method_comparison.csv   (compare_methods.py on data/demo)
    captures/leakage_check.json      (check_leakage.py)
    captures/own_comparison.csv      (held-out comparison on data/own, once it exists)

    python vision/results_summary.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPTURES = ROOT / "captures"
DEMO_CSV = CAPTURES / "method_comparison.csv"
LEAK_JSON = CAPTURES / "leakage_check.json"
OWN_CSV = CAPTURES / "own_comparison.csv"
OUT_MD = CAPTURES / "RESULTS_SUMMARY.md"
METHODS = ["OpenCV", "YOLO"]

DEMO_LABEL = "Dataset images - NOT held-out (dataset is a few slides photographed repeatedly)"
FAIR_LABEL = "Not possible - no independent images in this dataset"
OWN_LABEL = "Held-out: our own samples"
COLUMNS = ["Method", "Data", "Count agreement %", "MAE", "Fibre recall (classed as fibre)",
           "Fibre found as any type"]

CREDIT = ('Microscope images and labels: "Microplastics Detection Sediment" by Hina (workspace `hina-tmh4j`), '
          "Roboflow Universe, https://universe.roboflow.com/hina-tmh4j/microplastics-detection-sediment, "
          "licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Images are unchanged; "
          "annotations drawn on them are HydroLoop's own detections.")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(num: float, den: float) -> float | None:
    return round(100 * num / den, 1) if den else None


def metrics(rows: list[dict], method: str, true_col: str = "labels", fibre_col: str = "true_fibres") -> dict:
    """Mean agreement %, MAE and fibre recall for one method from comparison rows."""
    n = len(rows)
    true = [int(r[true_col]) for r in rows]
    det = [int(r[f"{method}_count"]) for r in rows]
    fib = sum(int(r[fibre_col]) for r in rows)
    return {
        "agreement": round(sum(float(r[f"{method}_agreement_pct"]) for r in rows) / n, 1),
        "mae": round(sum(abs(d - t) for d, t in zip(det, true)) / n, 2),
        "fibre_recall": pct(sum(int(r[f"{method}_fibres_found"]) for r in rows), fib),
        "fibre_any": (pct(sum(int(r[f"{method}_fibres_found_any"]) for r in rows), fib)
                      if f"{method}_fibres_found_any" in rows[0] else None),
        "images": n,
    }


def fmt(v, suffix="") -> str:
    return "n/a" if v is None else f"{v}{suffix}"


def table_rows(demo: list[dict] | None, own: list[dict] | None) -> list[list[str]]:
    rows = []
    for m in METHODS:
        if demo:
            s = metrics(demo, m)
            rows.append([m, DEMO_LABEL, fmt(s["agreement"], "%"), fmt(s["mae"]),
                         fmt(s["fibre_recall"], "%"), fmt(s["fibre_any"], "%")])
        else:
            rows.append([m, DEMO_LABEL, "not run", "", "", ""])
    for m in METHODS:
        rows.append([m, FAIR_LABEL, "-", "-", "-", "-"])
    if own:
        for m in METHODS:
            s = metrics(own, m, true_col="total", fibre_col="fibres")
            rows.append([m, OWN_LABEL, fmt(s["agreement"], "%"), fmt(s["mae"]),
                         fmt(s["fibre_recall"], "%"), fmt(s["fibre_any"], "%")])
    return rows


def markdown_table(rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def text_table(rows: list[list[str]]) -> str:
    widths = [max(len(str(x)) for x in col) for col in zip(COLUMNS, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths))  # noqa: E731
    return "\n".join([line(COLUMNS), line(["-" * w for w in widths])] + [line(r) for r in rows])


def leakage_text(leak: dict | None) -> str:
    if not leak:
        return "_Leakage check not run (`python vision/check_leakage.py`)._"
    a, b = leak["phash64_whole"], leak["phash256_view"]
    n = leak["test_images"]
    return f"""We tried to build a fair test set from the dataset's **test split only** and remove any test image
that is a near-duplicate of a train/valid image (perceptual hash, phash). Result: **{a['test_within_threshold']} of {n}
test images were near-duplicates, so all of them would be removed: no independent test images remain.**

- **64-bit phash, whole image** (threshold {a['threshold']}): {a['test_within_threshold']}/{n} test images are within
  {a['threshold']} of a train/valid image (nearest distance median {a['nearest_train_valid']['median']:g}). But this hash is
  too coarse for these photos: *different* test photos are only {a['test_vs_test']['min']}-{a['test_vs_test']['max']} apart,
  because the black surround and the bright oval dominate it.
- **256-bit phash of the lit view only** (surround cropped away, threshold {b['threshold']}): this hash does separate
  different photos (median {b['test_vs_test']['median']:g} apart), yet {b['test_within_threshold']}/{n} test images still have a
  train/valid image within {b['nearest_train_valid']['max']} (median {b['nearest_train_valid']['median']:g}). Side by side these
  are the same slide with the same particles in the same places.
- Conclusion: the dataset is a small number of slides photographed many times, and copies of every
  test scene are in the training data. Any split of it (by folder or by scene) is leaky."""


def own_section(own: list[dict] | None) -> str:
    if not own:
        return (f"## {OWN_LABEL}\n\n_Pending: no photos yet. Add photos and hand counts to `data/own/` "
                "(see `data/own/README.md`)._")
    lines = [f"## {OWN_LABEL}", "",
             f"{len(own)} photos taken by the team; counts are hand counts in `data/own/ground_truth.csv`. "
             "Neither method has seen these images. Fibre recall here is count-based "
             "(min(detected fibres, counted fibres) / counted fibres per photo), because the photos have no boxes.", "",
             "| Photo | Hand count | OpenCV | YOLO | Fibres (hand) | OpenCV fibres | YOLO fibres |",
             "|---|---|---|---|---|---|---|"]
    for r in own:
        lines.append(f"| {r['image']} | {r['total']} | {r['OpenCV_count']} | {r['YOLO_count']} | {r['fibres']} | "
                     f"{r['OpenCV_fibres']} | {r['YOLO_fibres']} |")
    return "\n".join(lines)


def build(demo, leak, own) -> tuple[str, str]:
    rows = table_rows(demo, own)
    demo_n = len(demo) if demo else 0
    md = f"""# HydroLoop results summary

_Generated {date.today().isoformat()} by `vision/results_summary.py`._

## Results

{markdown_table(rows)}

- **Count agreement %** = mean over images of max(0, 1 - |detected - true| / true) x 100.
  **MAE** = mean absolute error in particles per image.
- **Fibre recall (classed as fibre)** = share of labelled fibres matched by a detection the method called a
  fibre (detection box centre inside the label box). **Found as any type** ignores the class.
- Demo set: {demo_n} images from the dataset's valid/test splits (`data/demo/`), labels from the dataset (all 4 classes).
- OpenCV: classical image processing, never trained. YOLO: YOLOv8n trained 50 epochs on this dataset in Colab.

## Why there is no fair test on the dataset

{leakage_text(leak)}

{own_section(own)}

## Limitations (honest note)

- **YOLO's dataset numbers are not a measure of skill.** It was trained on near-copies of the demo slides,
  so its 100% fibre recall mostly shows it remembers these exact particles.
- **OpenCV's dataset numbers are fairer but not perfect.** It was never trained, but its settings were
  adjusted once while looking at these images (ignoring the dark microscope surround).
- **Only {demo_n} images showing about 4 distinct scenes**, all from one microscope setup. Small sample, no error bars.
- **Count agreement can hide mistakes**: missed particles and false detections cancel out. OpenCV finds only about
  a quarter of fibres as fibres, and mostly misses translucent beads and films.
- **"Suspected" microplastics only**: neither method can tell plastic from other particles (sand, fibres
  of natural origin). That needs a stain (Nile Red, fluor mode) or spectroscopy.
- Phone photos of real HydroLoop samples will look different from these microscope images; expect both
  methods, especially YOLO, to change there.

## Dataset credit

{CREDIT}
"""
    console = text_table(rows)
    return md, console


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--demo", default=str(DEMO_CSV))
    ap.add_argument("--leak", default=str(LEAK_JSON))
    ap.add_argument("--own", default=str(OWN_CSV))
    ap.add_argument("--out", default=str(OUT_MD))
    args = ap.parse_args(argv)

    demo = read_csv(Path(args.demo)) if Path(args.demo).exists() else None
    leak = json.loads(Path(args.leak).read_text(encoding="utf-8")) if Path(args.leak).exists() else None
    own = read_csv(Path(args.own)) if Path(args.own).exists() else None
    if not demo:
        print(f"warning: {args.demo} missing; run vision/compare_methods.py first", file=sys.stderr)
    md, console = build(demo, leak, own)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(console)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
