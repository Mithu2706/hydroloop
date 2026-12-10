"""Render captures/video/detection.mp4: each demo image, then its OpenCV detections, with counts appearing.

Per image (default 3 s): original -> crossfade to annotated -> OpenCV count ticks up next to the
dataset label count. 1920x1080, 30 fps, H.264. Uses the unchanged detection code (hydroloop_counter.detect).

    python video/make_detection_clip.py
    python video/make_detection_clip.py --seconds 2.5 --images 20 375-c 50
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vision"))
import hydroloop_counter as hc  # noqa: E402

DEMO = ROOT / "data" / "demo"
OUT = ROOT / "captures" / "video" / "detection.mp4"
W, H, FPS = 1920, 1080, 30
BG, TEXT, MUTED, BLUE, GREEN, CARD = (15, 17, 21), (242, 242, 242), (154, 163, 178), (106, 171, 241), (10, 172, 35), (24, 27, 34)
FONT = next((p for p in (Path("C:/Windows/Fonts/arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial.ttf"))
             if p.exists()), Path("C:/Windows/Fonts/arial.ttf"))
FONT_B = next((p for p in (Path("C:/Windows/Fonts/arialbd.ttf"),
                           Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")) if p.exists()),
              Path("C:/Windows/Fonts/arialbd.ttf"))
IMG = 860  # displayed image size


def font(size: int, bold: bool = False):
    path = FONT_B if bold else FONT
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def short(name: str) -> str:
    return name.split("_png")[0].split(".rf.")[0].split("_jpg")[0]


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def labels_for(truth_csv: Path) -> dict[str, int]:
    with truth_csv.open(newline="", encoding="utf-8") as f:
        return {short(r["filename"]): int(r["total_labels"]) for r in csv.DictReader(f)}


def prepare(path: Path) -> dict:
    bgr = hc.read_image(path)
    particles, _ = hc.detect(bgr)
    fragments, fibres = hc.split_counts(particles)
    annotated = hc.annotate(bgr, particles)
    to_rgb = lambda a: Image.fromarray(a[:, :, ::-1]).resize((IMG, IMG), Image.LANCZOS)  # noqa: E731
    return {"name": short(path.name), "orig": to_rgb(bgr), "ann": to_rgb(annotated),
            "count": len(particles), "fragments": fragments, "fibres": fibres}


def frame(item: dict, label: int | None, t: float, dur: float, idx: int, total: int) -> np.ndarray:
    canvas = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(canvas)
    # timeline: 0-0.27 original, 0.27-0.47 crossfade, 0.47-0.85 counts tick up, then hold
    mix = ease((t / dur - 0.27) / 0.2)
    img = Image.blend(item["orig"], item["ann"], mix)
    x0, y0 = 110, 80
    canvas.paste(img, (x0, y0))
    d.rounded_rectangle([x0 - 2, y0 - 2, x0 + IMG + 2, y0 + IMG + 2], radius=8, outline=(42, 47, 58), width=2)

    px = x0 + IMG + 90
    d.text((px, 90), "DETECTION", font=font(30), fill=BLUE)
    d.text((px, 135), f"Demo image {item['name']}", font=font(60, True), fill=TEXT)
    d.text((px, 215), f"{idx} of {total}", font=font(30), fill=MUTED)
    stage = "Microscope image" if mix < 0.5 else "OpenCV detections"
    d.text((px, 290), stage, font=font(38), fill=TEXT)
    if mix >= 0.5:
        d.text((px, 345), "green = fragment   ", font=font(30), fill=GREEN)
        d.text((px + d.textlength("green = fragment   ", font=font(30)), 345), "blue = fibre", font=font(30), fill=BLUE)

    k = ease((t / dur - 0.47) / 0.38)
    if k > 0:
        n = round(item["count"] * k)
        d.rounded_rectangle([px, 440, px + 360, 760], radius=22, fill=CARD, outline=(42, 47, 58))
        d.text((px + 34, 465), "OpenCV count", font=font(30), fill=MUTED)
        d.text((px + 34, 510), str(n), font=font(150, True), fill=BLUE)
        if label is not None:
            d.rounded_rectangle([px + 400, 440, px + 760, 760], radius=22, fill=CARD, outline=(42, 47, 58))
            d.text((px + 434, 465), "Dataset labels", font=font(30), fill=MUTED)
            d.text((px + 434, 510), str(label), font=font(150, True), fill=(163, 163, 163))
        if k >= 1:
            fr, fb = item["fragments"], item["fibres"]
            d.text((px, 800), f"{fr} fragment{'' if fr == 1 else 's'}  \u00b7  {fb} fibre{'' if fb == 1 else 's'}",
                   font=font(38), fill=TEXT)
    return np.asarray(canvas)


def render(names: list[str] | None, seconds: float, out: Path) -> Path:
    import imageio_ffmpeg

    files = sorted(DEMO.glob("*.jpg"))
    if names:
        files = [next(p for p in files if short(p.name) == n) for n in names]
    if not files:
        raise FileNotFoundError(f"no demo images in {DEMO}")
    labels = labels_for(DEMO / "ground_truth.csv")
    items = [prepare(p) for p in files]
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out), (W, H), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
                                         quality=8, macro_block_size=8)
    writer.send(None)
    per = int(round(seconds * FPS))
    for i, item in enumerate(items, 1):
        for f in range(per):
            writer.send(frame(item, labels.get(item["name"]), f / FPS, seconds, i, len(items)))
        print(f"{item['name']}: OpenCV {item['count']} (labels {labels.get(item['name'])})")
    writer.close()
    print(f"wrote {out} ({len(items) * seconds:.1f} s)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=3.0, help="seconds per image (default 3)")
    ap.add_argument("--images", nargs="*", help="short names to include (default: all demo images)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    render(args.images, args.seconds, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
