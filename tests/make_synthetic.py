"""Generate synthetic test images for the HydroLoop counter.

White-ish background (with light, seeded noise) containing a known number of
dark circles/ellipses (fragments) and thin dark rectangles (fibres).
Every object sits in its own 100x100 grid cell so nothing touches.

    python tests/make_synthetic.py          # writes data/demo/synthetic/synthetic_*.png

They live in a subfolder so `--batch data/demo` only sees the real demo images.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "data" / "demo" / "synthetic"

H, W, CELL = 480, 640, 100
BG, INK = 235, 40

# Expected results per image. "small_fragments" have radius 3 (area well under 100 px),
# used to test --min-area; everything else is well over 100 px.
EXPECTED = {
    "synthetic_1_fragments.png": {"fragments": 10, "fibres": 0, "small_fragments": 0},
    "synthetic_2_fibres.png": {"fragments": 0, "fibres": 6, "small_fragments": 0},
    "synthetic_3_mixed.png": {"fragments": 7, "fibres": 4, "small_fragments": 3},
}


def _cells():
    """Centres of the grid cells, row by row."""
    for r in range(H // CELL):
        for c in range(W // CELL):
            yield (c * CELL + CELL // 2 + 20, r * CELL + CELL // 2 + 20)


def _canvas(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 4, (H, W))
    return np.clip(BG + noise, 0, 255).astype(np.uint8)


def _circle(img, centre, r):
    cv2.circle(img, centre, r, INK, -1, cv2.LINE_AA)


def _ellipse(img, centre, axes, angle):
    cv2.ellipse(img, centre, axes, angle, 0, 360, INK, -1, cv2.LINE_AA)


def _fibre(img, centre, length, width, angle):
    box = cv2.boxPoints(((float(centre[0]), float(centre[1])), (float(length), float(width)), float(angle)))
    cv2.fillPoly(img, [np.round(box).astype(np.int32)], INK, cv2.LINE_AA)


def make_fragments() -> np.ndarray:
    img = _canvas(1)
    cells = _cells()
    for r in (6, 7, 8, 9, 7, 8):  # round fragments
        _circle(img, next(cells), r)
    for angle in (0, 35, 90, 140):  # oval fragments, aspect 2 -> still fragments
        _ellipse(img, next(cells), (12, 6), angle)
    return img


def make_fibres() -> np.ndarray:
    img = _canvas(2)
    cells = _cells()
    for length, angle in ((50, 0), (60, 30), (70, 45), (55, 90), (65, 120), (60, 160)):
        _fibre(img, next(cells), length, 5, angle)
    return img


def make_mixed() -> np.ndarray:
    img = _canvas(3)
    cells = _cells()
    for r in (9, 9, 10, 10):  # large fragments
        _circle(img, next(cells), r)
    for _ in range(3):  # small fragments
        _circle(img, next(cells), 3)
    for angle in (10, 60, 100, 150):  # fibres
        _fibre(img, next(cells), 60, 5, angle)
    return img


def make_all(out_dir: Path = DEMO_DIR) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "synthetic_1_fragments.png": make_fragments,
        "synthetic_2_fibres.png": make_fibres,
        "synthetic_3_mixed.png": make_mixed,
    }
    paths = {}
    for name, build in builders.items():
        path = out_dir / name
        cv2.imwrite(str(path), cv2.cvtColor(build(), cv2.COLOR_GRAY2BGR))
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name, path in make_all().items():
        print(f"{path}  expected {EXPECTED[name]}")
