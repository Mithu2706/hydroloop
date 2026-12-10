"""Compare HydroLoop counts with the dataset's ground-truth labels.

Joins captures/batch_results.csv (from `hydroloop_counter.py --batch`) with
data/demo/ground_truth.csv (from `pick_demo_images.py`) on the image file name,
prints a table and writes captures/comparison.csv.

Per image:
    abs_error     = |detected - true|
    agreement_pct = max(0, 1 - abs_error / true) * 100   (100 = exact, 0 = off by 100% or more)
Overall: mean absolute error (MAE) and mean percentage agreement.

    python vision/compare.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCH_CSV = ROOT / "captures" / "batch_results.csv"
TRUTH_CSV = ROOT / "data" / "demo" / "ground_truth.csv"
OUT_CSV = ROOT / "captures" / "comparison.csv"
COLUMNS = ["image", "true_count", "detected_count", "abs_error", "agreement_pct",
           "true_fibres", "detected_fibres", "true_fragments", "detected_fragments"]


def agreement(true: int, detected: int) -> float:
    if true <= 0:
        return 100.0 if detected == 0 else 0.0
    return max(0.0, 1.0 - abs(detected - true) / true) * 100.0


def compare(batch_rows: list[dict], truth_rows: list[dict]) -> list[dict]:
    """One comparison row per image present in both files (matched on file name)."""
    truth = {r["filename"]: r for r in truth_rows}
    rows = []
    for b in batch_rows:
        name = Path(b["image"].replace("\\", "/")).name
        t = truth.get(name)
        if t is None:
            continue
        true, det = int(t["total_labels"]), int(b["count"])
        rows.append({
            "image": name,
            "true_count": true,
            "detected_count": det,
            "abs_error": abs(det - true),
            "agreement_pct": round(agreement(true, det), 1),
            "true_fibres": int(t["fibre_labels"]),
            "detected_fibres": int(b["fibres"]),
            "true_fragments": int(t["fragment_labels"]),
            "detected_fragments": int(b["fragments"]),
        })
    return rows


def summary(rows: list[dict]) -> tuple[float, float]:
    """(mean absolute error, mean percentage agreement)."""
    if not rows:
        return float("nan"), float("nan")
    mae = sum(r["abs_error"] for r in rows) / len(rows)
    agree = sum(r["agreement_pct"] for r in rows) / len(rows)
    return round(mae, 2), round(agree, 1)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--batch", default=str(BATCH_CSV))
    ap.add_argument("--truth", default=str(TRUTH_CSV))
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args(argv)

    for p in (args.batch, args.truth):
        if not Path(p).exists():
            print(f"missing {p}", file=sys.stderr)
            return 1
    rows = compare(read_csv(Path(args.batch)), read_csv(Path(args.truth)))
    if not rows:
        print("no images in common between the two files", file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"{'image':<14}{'true':>6}{'detected':>10}{'abs err':>9}{'agree %':>9}"
          f"{'fib t/d':>10}{'frag t/d':>10}")
    for r in rows:
        short = r["image"].split(".rf.")[0]
        print(f"{short:<14}{r['true_count']:>6}{r['detected_count']:>10}{r['abs_error']:>9}"
              f"{r['agreement_pct']:>9.1f}{r['true_fibres']:>6}/{r['detected_fibres']:<3}"
              f"{r['true_fragments']:>6}/{r['detected_fragments']:<3}")
    mae, agree = summary(rows)
    print(f"\n{len(rows)} images   mean absolute error: {mae}   mean agreement: {agree}%")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
