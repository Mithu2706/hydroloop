"""HydroLoop microplastic particle counter.

Detects suspected microplastic particles in a camera frame or image and
splits them into fragments and fibres.

Modes
-----
bright (default)  dark particles on a bright background (brightfield / backlit filter)
fluor             Nile Red stained particles glowing orange/red under blue/UV light

Examples
--------
    python vision/hydroloop_counter.py                                   # webcam 0, live
    python vision/hydroloop_counter.py --source data/demo/sample.png     # image, live window
    python vision/hydroloop_counter.py --source img.png --headless       # one image -> JSON
    python vision/hydroloop_counter.py --batch data/demo                 # folder -> CSV
    python vision/hydroloop_counter.py --esp32 192.168.4.1 --um-per-px 2.5

Live keys: b baseline, i inlet, o outlet, s snapshot, q quit.

In bright mode, frames with a dark surround (a round microscope view) are detected
automatically and only the lit view is searched, so its edge isn't counted as a
particle. --no-view-mask turns this off.

Settings
--------
All detection settings live in `Params`. The defaults are the v0 settings that produced the
published results, so leaving the new flags off reproduces them exactly.

    --params vision/best_params.json   load settings written by vision/tune.py
    --fibre-shape skeleton             also class *curved* fibres as fibres (off by default)

The pure functions (make_mask, detect, split_counts, apply_baseline,
efficiency) have no side effects and are what the tests exercise.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import sys
import threading
import time
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CAPTURES_DIR = ROOT / "captures"
DEFAULT_LOG = CAPTURES_DIR / "hydroloop_log.csv"

FIBRE_ASPECT = 4.0  # long/short side of the min-area rectangle at or above which a particle is a fibre
KERNEL = np.ones((3, 3), np.uint8)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

CSV_COLUMNS = [
    "timestamp", "event", "mode", "raw_count", "baseline", "count", "fragments", "fibres",
    "inlet", "outlet", "removal_efficiency_pct", "esp32_status", "image_file",
]
BATCH_COLUMNS = ["image", "mode", "count", "fragments", "fibres", "annotated_file"]

# BGR colours
FRAGMENT_COLOUR = (0, 255, 0)  # green
FIBRE_COLOUR = (255, 0, 0)     # blue

FIBRE_SHAPES = ("rect", "skeleton")


# --------------------------------------------------------------------------- settings

@dataclass(frozen=True)
class Params:
    """Detection settings. The defaults are the v0 settings behind the published results."""

    block: int = 31                     # bright mode: adaptive-threshold neighbourhood, px (odd, >= 3)
    c: float = 10                       # bright mode: how much darker than its neighbourhood a pixel must be
    open_px: int = 3                    # morphological open kernel, px (removes specks)
    close_px: int = 3                   # morphological close kernel, px (joins small gaps)
    min_area: float = 15                # particle area limits, px
    max_area: float = 50000
    fibre_aspect: float = FIBRE_ASPECT  # length/width at or above which a particle is a fibre
    fibre_shape: str = "rect"           # "rect": min-area rectangle (v0). "skeleton": also measures
                                        # length along the particle, so curved fibres count as fibres
    fibre_uniform: float = 0.8          # skeleton only: area / (length x thickest point) a curved
                                        # particle needs to count as a fibre (1 = evenly thick)

    def __post_init__(self):
        if self.block < 3 or self.block % 2 == 0:
            raise ValueError(f"block must be an odd number >= 3, got {self.block}")
        if self.open_px < 1 or self.close_px < 1:
            raise ValueError("open_px and close_px must be >= 1")
        if self.min_area < 0 or self.min_area > self.max_area:
            raise ValueError(f"min_area ({self.min_area}) must be between 0 and max_area ({self.max_area})")
        if self.fibre_aspect <= 1:
            raise ValueError(f"fibre_aspect must be > 1, got {self.fibre_aspect}")
        if not 0 <= self.fibre_uniform <= 1:
            raise ValueError(f"fibre_uniform must be between 0 and 1, got {self.fibre_uniform}")
        if self.fibre_shape not in FIBRE_SHAPES:
            raise ValueError(f"fibre_shape must be one of {FIBRE_SHAPES}, got {self.fibre_shape!r}")


DEFAULT_PARAMS = Params()
PARAM_NAMES = tuple(f.name for f in fields(Params))


def params_from_dict(d: dict) -> Params:
    """Params from a dict. Accepts a bare dict or best_params.json ({"params": {...}, ...})."""
    d = d.get("params", d)
    unknown = set(d) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    types = {f.name: f.type for f in fields(Params)}
    clean = {k: (int(v) if types[k] == "int" else str(v) if types[k] == "str" else float(v)) for k, v in d.items()}
    return Params(**clean)


def load_params(path: str | Path) -> Params:
    """Read settings from a JSON file such as vision/best_params.json."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"settings file not found: {path}")
    return params_from_dict(json.loads(path.read_text(encoding="utf-8")))


def params_dict(p: Params) -> dict:
    return asdict(p)


# --------------------------------------------------------------------------- detection (pure)

VIEW_DARK_LEVEL = 50      # grey level below which a pixel is part of the dark surround
VIEW_MIN_DARK = 0.05      # only look for a lit view if at least this share of the frame is dark
VIEW_MIN_LIT = 0.10       # ...and the lit view covers at least this share
VIEW_EDGE_MARGIN = 9      # px trimmed off the inside of the view's edge


def view_mask(gray: np.ndarray) -> np.ndarray | None:
    """Mask (255 inside) of the lit field of view, shrunk slightly away from its edge.

    Microscope and phone-through-eyepiece photos show a round lit view surrounded by black.
    The adaptive threshold sees the lit/dark boundary as one huge dark "particle", so
    bright-mode detection ignores everything outside this mask. Returns None when the frame
    has no real dark surround (e.g. an evenly lit filter), meaning: use the whole frame.
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    lit = (blur >= VIEW_DARK_LEVEL).astype(np.uint8)
    if 1 - lit.mean() < VIEW_MIN_DARK:
        return None
    contours, _ = cv2.findContours(lit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < VIEW_MIN_LIT * gray.size:
        return None
    view = np.zeros_like(gray, np.uint8)
    cv2.drawContours(view, [biggest], -1, 255, -1)  # filled, so dark particles inside stay in
    k = 2 * VIEW_EDGE_MARGIN + 1
    return cv2.erode(view, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def make_mask(image: np.ndarray, mode: str = "bright", ignore_outside_view: bool = True,
              params: Params | None = None) -> np.ndarray:
    """Return the cleaned binary mask (255 = particle) for an image.

    In bright mode, if the frame has a dark surround (a microscope view), everything outside
    the lit view is ignored unless ignore_outside_view is False.
    """
    p = params or DEFAULT_PARAMS
    if mode == "bright":
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        mask = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, p.block, p.c
        )
        view = view_mask(gray) if ignore_outside_view else None
        if view is not None:
            mask = cv2.bitwise_and(mask, view)
    elif mode == "fluor":
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        low = cv2.inRange(hsv, (0, 80, 120), (35, 255, 255))
        high = cv2.inRange(hsv, (160, 80, 120), (179, 255, 255))
        mask = cv2.bitwise_or(low, high)
    else:
        raise ValueError(f"unknown mode {mode!r}, expected 'bright' or 'fluor'")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((p.open_px, p.open_px), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((p.close_px, p.close_px), np.uint8))
    return mask


# --------------------------------------------------------------------------- fibre shape (skeleton)

def thin(binary: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: reduce a binary shape (nonzero = foreground) to a 1-px-wide skeleton.

    Plain NumPy, so it needs no opencv-contrib or scikit-image. Returns a uint8 0/1 array.
    """
    im = np.pad((binary > 0).astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4 = im[:-2, 1:-1], im[:-2, 2:], im[1:-1, 2:]
            p5, p6, p7 = im[2:, 2:], im[2:, 1:-1], im[2:, :-2]
            p8, p9 = im[1:-1, :-2], im[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            b = sum(n.astype(np.int16) for n in ring[:8])
            a = sum(((ring[i] == 0) & (ring[i + 1] == 1)).astype(np.int16) for i in range(8))
            if step == 0:
                c1, c2 = (p2 & p4 & p6) == 0, (p4 & p6 & p8) == 0
            else:
                c1, c2 = (p2 & p4 & p8) == 0, (p2 & p6 & p8) == 0
            core = im[1:-1, 1:-1]
            remove = (core == 1) & (b >= 2) & (b <= 6) & (a == 1) & c1 & c2
            if remove.any():
                core[remove] = 0  # core is a view, so this updates im
                changed = True
        if not changed:
            return im[1:-1, 1:-1]


_STEPS = [(-1, -1, math.sqrt(2)), (-1, 0, 1.0), (-1, 1, math.sqrt(2)), (0, -1, 1.0),
          (0, 1, 1.0), (1, -1, math.sqrt(2)), (1, 0, 1.0), (1, 1, math.sqrt(2))]


def skeleton_length(skel: np.ndarray) -> float:
    """Longest path along a skeleton, in px (diagonal steps count sqrt 2).

    Uses the longest of the shortest paths (two Dijkstra passes), so short side-branches from
    jagged edges don't add to the length. Exact for tree-shaped skeletons, close for loops.
    """
    pts = list(zip(*np.nonzero(skel)))
    if len(pts) < 2:
        return 0.0
    on = set(pts)

    def farthest(start):
        dist = {start: 0.0}
        heap = [(0.0, start)]
        while heap:
            d, (y, x) = heapq.heappop(heap)
            if d > dist[(y, x)]:
                continue
            for dy, dx, w in _STEPS:
                n = (y + dy, x + dx)
                if n in on and d + w < dist.get(n, math.inf):
                    dist[n] = d + w
                    heapq.heappush(heap, (d + w, n))
        end = max(dist, key=dist.get)
        return end, dist[end]

    end, _ = farthest(pts[0])
    _, length = farthest(end)
    return length


def skeleton_shape(region: np.ndarray) -> tuple[float, float]:
    """(length, width) in px of one particle's binary region, measured along its skeleton.

    length: the longest path along the centre line (skeleton) plus one width, because thinning
    trims about half a width off each end. A curled fibre gives its length along the curve,
    not the size of its bounding box.
    width: the particle's thickest point (twice the largest distance from the centre line to
    the edge). Using the thickest point, not the average, keeps tapering shards and wedges as
    fragments: a fibre is about equally thick along its whole length.
    A straight 40x10 bar gives about 40x10; a disc gives about 1:1.
    """
    if not np.any(region):
        return 0.0, 0.0
    padded = np.pad((region > 0).astype(np.uint8), 1)
    skel = thin(padded)
    s = skeleton_length(skel)
    half = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[skel > 0]
    width = max(2.0 * float(half.max()) - 1.0, 1.0) if half.size else 1.0
    return s + width, width


SOLID_GAP_SHARE = 0.25  # the hull gap must be at least this share of the region to be checked
GAP_PAD = 6             # px of background sampled around the hull


def encloses_particle(gray: np.ndarray, contour: np.ndarray) -> bool:
    """True if the space a curved outline wraps around is itself particle-coloured.

    The adaptive threshold only marks the rim of particles wider than its block, and a broken
    rim gives a thin C-shaped outline. A real curved fibre wraps around background; a broken rim
    wraps around the rest of the dark (or, in fluor mode, bright) particle. Compares the mean
    grey level of the wrapped gap with the outline's and with the background just outside.
    """
    x, y, bw, bh = cv2.boundingRect(contour)
    x0, y0 = max(x - GAP_PAD, 0), max(y - GAP_PAD, 0)
    x1, y1 = min(x + bw + GAP_PAD, gray.shape[1]), min(y + bh + GAP_PAD, gray.shape[0])
    crop = gray[y0:y1, x0:x1].astype(np.float32)
    region = np.zeros(crop.shape, np.uint8)
    cv2.drawContours(region, [contour], -1, 1, -1, offset=(-x0, -y0))
    hull = np.zeros(crop.shape, np.uint8)
    cv2.drawContours(hull, [cv2.convexHull(contour)], -1, 1, -1, offset=(-x0, -y0))
    gap = (hull == 1) & (region == 0)
    if gap.sum() < SOLID_GAP_SHARE * region.sum():
        return False
    ring = (cv2.dilate(hull, np.ones((2 * GAP_PAD - 1,) * 2, np.uint8)) == 1) & (hull == 0)
    if not ring.any():
        return False
    m_region, m_gap, m_bg = crop[region == 1].mean(), crop[gap].mean(), crop[ring].mean()
    return abs(m_gap - m_region) < 0.5 * abs(m_bg - m_region)


def classify(contour: np.ndarray, params: Params | None = None, gray: np.ndarray | None = None) -> dict:
    """Measure one contour and label it fibre or fragment.

    "rect" shape (default): length/width of the min-area rectangle, as in v0.
    "skeleton" shape: additionally measures length along the particle's centre line. A curved
    particle counts as a fibre if that length is at least fibre_aspect x its thickest point AND it
    is evenly thick (area / (length x thickest point) >= fibre_uniform), so crescents, wedges and
    notched blobs stay fragments. Straight fibres are still caught by the rectangle, as in v0.
    gray (the grey image) lets it reject broken rims of large particles (see encloses_particle).
    """
    p = params or DEFAULT_PARAMS
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    long_px = max(w, h)
    short_px = max(min(w, h), 1.0)  # avoid divide-by-zero on 1-px-wide lines
    aspect = long_px / short_px
    out = {
        "area_px": float(cv2.contourArea(contour)),
        "long_px": float(long_px),
        "short_px": float(min(w, h)),
        "aspect": float(aspect),
        "center": (float(cx), float(cy)),
        "angle": float(angle),
        "shape": "rect",
    }
    if p.fibre_shape == "skeleton" and not (gray is not None and encloses_particle(gray, contour)):
        x, y, bw, bh = cv2.boundingRect(contour)
        # Filled outline, not the mask: the adaptive threshold often leaves particles wider than
        # its block hollow (only the rim is darker than its surroundings), and a hollow ring
        # would thin to a long loop and look like a fibre.
        own = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(own, [contour], -1, 1, -1, offset=(-x, -y))
        length, width = skeleton_shape(own)
        uniform = np.count_nonzero(own) / (length * width) if length * width > 0 else 0.0
        if uniform >= p.fibre_uniform and length / max(width, 1.0) > aspect:
            out.update(long_px=float(length), short_px=float(width),
                       aspect=float(length / max(width, 1.0)), shape="skeleton")
    out["kind"] = "fibre" if out["aspect"] >= p.fibre_aspect else "fragment"
    return out


def detect(
    image: np.ndarray,
    mode: str = "bright",
    min_area: float | None = None,
    max_area: float | None = None,
    ignore_outside_view: bool = True,
    params: Params | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Detect particles. Returns (particles, mask); each particle also carries its 'contour'.

    params holds every setting (default: the v0 settings); min_area / max_area, if given,
    override the ones in params.
    """
    p = params or DEFAULT_PARAMS
    if min_area is not None or max_area is not None:
        p = replace(p, min_area=p.min_area if min_area is None else min_area,
                    max_area=p.max_area if max_area is None else max_area)
    mask = make_mask(image, mode, ignore_outside_view, p)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gray = None
    if p.fibre_shape == "skeleton":
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    particles = []
    for c in contours:
        area = cv2.contourArea(c)
        if p.min_area <= area <= p.max_area:
            part = classify(c, p, gray)
            part["contour"] = c
            particles.append(part)
    return particles, mask


def split_counts(particles: list[dict]) -> tuple[int, int]:
    """Return (fragments, fibres)."""
    fibres = sum(1 for p in particles if p["kind"] == "fibre")
    return len(particles) - fibres, fibres


def apply_baseline(raw_count: int, baseline: int | None) -> int:
    """Subtract the clean-water control count, never going below zero."""
    return max(0, raw_count - (baseline or 0))


def efficiency(inlet: float | None, outlet: float | None) -> float | None:
    """Removal efficiency % = (inlet - outlet) / inlet * 100, or None if it can't be computed."""
    if inlet is None or outlet is None or inlet <= 0:
        return None
    return round((inlet - outlet) / inlet * 100.0, 2)


def particle_json(p: dict, um_per_px: float = 0) -> dict:
    """JSON-safe view of a particle (no contour); sizes in µm when um_per_px > 0."""
    out = {
        "kind": p["kind"],
        "area_px": round(p["area_px"], 1),
        "length_px": round(p["long_px"], 1),
        "width_px": round(p["short_px"], 1),
        "aspect": round(p["aspect"], 2),
        "center": [round(p["center"][0], 1), round(p["center"][1], 1)],
    }
    if um_per_px > 0:
        out["length_um"] = round(p["long_px"] * um_per_px, 1)
        out["width_um"] = round(p["short_px"] * um_per_px, 1)
    return out


# --------------------------------------------------------------------------- drawing

def annotate(image: np.ndarray, particles: list[dict], um_per_px: float = 0) -> np.ndarray:
    """Copy of the image with fragments outlined green and fibres blue."""
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for p in particles:
        colour = FIBRE_COLOUR if p["kind"] == "fibre" else FRAGMENT_COLOUR
        cv2.drawContours(out, [p["contour"]], -1, colour, 2)
        if um_per_px > 0:
            x, y = int(p["center"][0]), int(p["center"][1])
            label = f"{p['long_px'] * um_per_px:.0f}um"
            cv2.putText(out, label, (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)
    return out


def draw_header(image: np.ndarray, lines: list[str]) -> np.ndarray:
    """Draw a black box with white text lines in the top-left corner (in place)."""
    font, scale, thick, line_h, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1, 20, 8
    width = max(cv2.getTextSize(t, font, scale, thick)[0][0] for t in lines) + 2 * pad
    height = line_h * len(lines) + pad
    cv2.rectangle(image, (0, 0), (min(width, image.shape[1] - 1), height), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        y = pad + line_h * (i + 1) - 6
        scale_i = 0.65 if i == 0 else scale
        cv2.putText(image, text, (pad, y), font, scale_i, (255, 255, 255), thick, cv2.LINE_AA)
    return image


# --------------------------------------------------------------------------- I/O helpers

def read_image(path: str | Path) -> np.ndarray:
    """cv2.imread that also handles non-ASCII Windows paths."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return img


def write_image(path: str | Path, image: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise IOError(f"could not encode image: {path}")
    buf.tofile(str(path))
    return path


def project_path(path: str | Path) -> str:
    """Path as written to logs and CSVs: relative to the project when inside it, so saved files
    don't contain personal folder names; unchanged otherwise."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def log_event(path: str | Path, row: dict) -> None:
    """Append one row to the CSV log, writing the header if the file is new or empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore", restval="")
        if new:
            writer.writeheader()
        writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


# --------------------------------------------------------------------------- ESP32

def esp32_url(host: str, n: int) -> str:
    host = host.strip().removeprefix("http://").removeprefix("https://").rstrip("/")
    return f"http://{host}/count?n={n}"


def send_count(host: str, n: int, timeout: float = 2.0) -> str:
    """GET http://<host>/count?n=<n>. Never raises; returns a short status string."""
    import requests  # imported lazily so the pure functions don't need it

    try:
        r = requests.get(esp32_url(host, n), timeout=timeout)
        return f"ok {r.status_code} (n={n})" if r.ok else f"HTTP {r.status_code}"
    except requests.exceptions.Timeout:
        return "error: timeout"
    except requests.exceptions.ConnectionError:
        return "error: no connection"
    except Exception as e:  # noqa: BLE001 - the counter must never crash on network problems
        return f"error: {type(e).__name__}"


class Esp32Sender:
    """Sends counts on a background thread so a slow ESP32 never freezes the video."""

    def __init__(self, host: str | None, timeout: float = 2.0):
        self.host = host
        self.timeout = timeout
        self.status = "disabled" if not host else "waiting"
        self._thread: threading.Thread | None = None

    def send(self, n: int) -> None:
        if not self.host or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(target=self._run, args=(n,), daemon=True)
        self._thread.start()

    def _run(self, n: int) -> None:
        self.status = send_count(self.host, n, self.timeout)


# --------------------------------------------------------------------------- headless / batch

def analyse(image, mode, min_area=None, max_area=None, um_per_px=0, baseline=0, ignore_outside_view=True,
            params: Params | None = None):
    """Detect + count + annotate one image. Returns (result_dict, annotated_image)."""
    particles, _ = detect(image, mode, min_area, max_area, ignore_outside_view, params)
    fragments, fibres = split_counts(particles)
    result = {
        "mode": mode,
        "raw_count": len(particles),
        "baseline": baseline,
        "count": apply_baseline(len(particles), baseline),
        "fragments": fragments,
        "fibres": fibres,
        "particles": [particle_json(p, um_per_px) for p in particles],
    }
    annotated = annotate(image, particles, um_per_px)
    draw_header(annotated, [
        f"Suspected microplastics: {result['count']}",
        f"Fragments: {fragments}   Fibres: {fibres}   Mode: {mode}",
    ])
    return result, annotated


def run_headless(args, out_dir: Path = CAPTURES_DIR) -> dict:
    src = Path(args.source)
    image = read_image(src)
    result, annotated = analyse(image, args.mode, um_per_px=args.um_per_px,
                                ignore_outside_view=args.view_mask, params=resolve_params(args))
    out_file = write_image(Path(out_dir) / f"{src.stem}_annotated.png", annotated)
    result = {"image": str(src), "annotated_file": project_path(out_file), **result}
    if args.esp32:
        result["esp32_status"] = send_count(args.esp32, result["count"])
    log_event(args.log, {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "event": "headless",
        "mode": args.mode, "raw_count": result["raw_count"], "baseline": 0, "count": result["count"],
        "fragments": result["fragments"], "fibres": result["fibres"],
        "esp32_status": result.get("esp32_status", "disabled"), "image_file": project_path(out_file),
    })
    return result


def run_batch(args, out_dir: Path = CAPTURES_DIR) -> Path:
    folder = Path(args.batch)
    if not folder.is_dir():
        raise NotADirectoryError(f"--batch folder not found: {folder}")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    params = resolve_params(args)
    out_dir = Path(out_dir)
    csv_path = out_dir / "batch_results.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BATCH_COLUMNS)
        writer.writeheader()
        for img_path in images:
            try:
                image = read_image(img_path)
            except FileNotFoundError as e:
                print(f"skip: {e}", file=sys.stderr)
                continue
            result, annotated = analyse(image, args.mode, um_per_px=args.um_per_px,
                                        ignore_outside_view=args.view_mask, params=params)
            out_file = write_image(out_dir / f"{img_path.stem}_annotated.png", annotated)
            writer.writerow({
                "image": str(img_path), "mode": args.mode, "count": result["count"],
                "fragments": result["fragments"], "fibres": result["fibres"],
                "annotated_file": project_path(out_file),
            })
            print(f"{img_path.name}: {result['count']} "
                  f"({result['fragments']} fragments, {result['fibres']} fibres)")
    print(f"wrote {csv_path} ({len(images)} images)")
    return csv_path


# --------------------------------------------------------------------------- live

def open_source(source: str):
    """Return a callable giving the next BGR frame (or None when the source ends)."""
    if source.isdigit():
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        cap = cv2.VideoCapture(int(source), backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise RuntimeError(f"could not open webcam {source}")

        def next_frame():
            ok, frame = cap.read()
            return frame if ok else None

        return next_frame, cap.release
    image = read_image(source)
    return (lambda: image.copy()), (lambda: None)


def run_live(args) -> None:
    next_frame, release = open_source(args.source)
    params = resolve_params(args)
    sender = Esp32Sender(args.esp32)
    baseline = 0
    inlet = outlet = None
    eff = None
    last_tick = 0.0
    main_win, mask_win = "HydroLoop counter", "HydroLoop mask"
    cv2.namedWindow(main_win, cv2.WINDOW_NORMAL)
    cv2.namedWindow(mask_win, cv2.WINDOW_NORMAL)

    def row(event, image_file=""):
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"), "event": event,
            "mode": args.mode, "raw_count": raw, "baseline": baseline, "count": count,
            "fragments": fragments, "fibres": fibres, "inlet": inlet, "outlet": outlet,
            "removal_efficiency_pct": eff, "esp32_status": sender.status, "image_file": image_file,
        }

    try:
        while True:
            frame = next_frame()
            if frame is None:
                print("source ended")
                break
            particles, mask = detect(frame, args.mode, ignore_outside_view=args.view_mask, params=params)
            raw = len(particles)
            count = apply_baseline(raw, baseline)
            fragments, fibres = split_counts(particles)

            view = annotate(frame, particles, args.um_per_px)
            fmt = lambda v: "-" if v is None else str(v)  # noqa: E731
            draw_header(view, [
                f"Suspected microplastics: {count}",
                f"Fragments: {fragments}  Fibres: {fibres}  (raw {raw}, baseline {baseline})",
                f"Inlet: {fmt(inlet)}  Outlet: {fmt(outlet)}  Removal: "
                + ("-" if eff is None else f"{eff:.1f}%"),
                f"ESP32: {sender.status}   Mode: {args.mode}",
                "b baseline | i inlet | o outlet | s snapshot | q quit",
            ])
            cv2.imshow(main_win, view)
            cv2.imshow(mask_win, mask)

            now = time.monotonic()
            if now - last_tick >= args.send_every:
                last_tick = now
                sender.send(count)
                log_event(args.log, row("live"))

            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                baseline = raw
                count = 0
                print(f"baseline set to {baseline}")
                log_event(args.log, row("baseline"))
            elif key in (ord("i"), ord("o"), ord("s")):
                event = {ord("i"): "inlet", ord("o"): "outlet", ord("s"): "snapshot"}[key]
                if event == "inlet":
                    inlet = count
                    eff = efficiency(inlet, outlet)
                elif event == "outlet":
                    outlet = count
                    eff = efficiency(inlet, outlet)
                path = write_image(CAPTURES_DIR / f"{event}_{stamp()}.png", view)
                msg = f"{event}: count {count} -> {path}"
                if event == "outlet":
                    msg += "\nremoval efficiency: " + (
                        "n/a (set inlet first, inlet must be > 0)" if eff is None else f"{eff:.1f}%")
                print(msg)
                log_event(args.log, row(event, project_path(path)))
            if cv2.getWindowProperty(main_win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        release()
        cv2.destroyAllWindows()


# --------------------------------------------------------------------------- CLI

def resolve_params(args) -> Params:
    """v0 defaults, then --params file, then --min-area / --max-area / --fibre-shape."""
    p = load_params(args.params) if getattr(args, "params", None) else DEFAULT_PARAMS
    over = {k: v for k, v in (("min_area", getattr(args, "min_area", None)),
                              ("max_area", getattr(args, "max_area", None)),
                              ("fibre_shape", getattr(args, "fibre_shape", None))) if v is not None}
    return replace(p, **over) if over else p


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HydroLoop microplastic particle counter")
    p.add_argument("--source", default="0", help="webcam index or image path (default 0)")
    p.add_argument("--mode", choices=["bright", "fluor"], default="bright")
    p.add_argument("--min-area", type=float, default=None, help="min contour area in px (default 15)")
    p.add_argument("--max-area", type=float, default=None, help="max contour area in px (default 50000)")
    p.add_argument("--params", default=None,
                   help="JSON settings file, e.g. vision/best_params.json from vision/tune.py "
                        "(default: the v0 settings)")
    p.add_argument("--fibre-shape", choices=FIBRE_SHAPES, default=None,
                   help="rect (v0 default) or skeleton (also classes curved fibres as fibres)")
    p.add_argument("--um-per-px", type=float, default=0, help="microns per pixel; 0 hides sizes")
    p.add_argument("--esp32", default=None, help="ESP32 host[:port] to send counts to")
    p.add_argument("--send-every", type=float, default=3.0, help="seconds between sends/log rows")
    p.add_argument("--log", default=str(DEFAULT_LOG), help="CSV log path")
    p.add_argument("--no-view-mask", dest="view_mask", action="store_false",
                   help="bright mode: don't ignore the dark surround of a microscope view")
    p.add_argument("--headless", action="store_true", help="process one image, print JSON, no windows")
    p.add_argument("--batch", default=None, help="run headless on every image in this folder")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        resolve_params(args)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except ValueError as e:
        if args.min_area is not None and args.max_area is not None and args.min_area > args.max_area:
            print("error: --min-area is larger than --max-area", file=sys.stderr)
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        if args.batch:
            run_batch(args)
        elif args.headless:
            if args.source.isdigit():
                print("error: --headless needs an image path in --source", file=sys.stderr)
                return 2
            print(json.dumps(run_headless(args), indent=2))
        else:
            run_live(args)
    except (FileNotFoundError, NotADirectoryError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
