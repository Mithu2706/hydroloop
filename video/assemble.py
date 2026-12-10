"""Assemble captures/video/hydroloop_v0_draft.mp4 (1920x1080, 30 fps, no audio) from the slides and clips.

Run after make_slides.py, record_simulator.py and make_detection_clip.py.
Each section fades in/out and carries a small caption bar at the bottom saying what it shows.

    python video/assemble.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "captures" / "video"
OUT = V / "hydroloop_v0_draft.mp4"
W, H, FPS = 1920, 1080, 30
FADE = 0.5
FONTS = ["C:/Windows/Fonts/arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
         "/Library/Fonts/Arial.ttf", "DejaVuSans.ttf"]  # Windows, macOS, fallback


def load_font(size: int):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size)

SIM_CAPTION = "Simulator mirrors planned ESP32 firmware logic - hardware being sourced"

# (caption, [(source, seconds), ...]); source is a PNG/video in captures/video.
# A video entry may be (name, seconds, start_offset).
SECTIONS = [
    ("HydroLoop v0 draft  \u00b7  Team ArchiTechs  \u00b7  eYIC#1549", [("title.png", 5)]),
    ("The problem: microplastics in water are hard to see and count", [("problem.png", 25)]),
    ("System overview: what works today, what is simulated, what is planned", [("pipeline.png", 30)]),
    ("OpenCV counter on 10 labelled microscope images from a public dataset (CC BY 4.0)",
     [("detection.mp4", 30), ("side_by_side_20.png", 6), ("side_by_side_375-c.png", 6),
      ("side_by_side_50.png", 6), ("summary_chart.png", 12)]),
    ("YOLOv8n trained on the dataset - no accuracy claimed until tested on independent samples",
     [("yolo_example.png", 20), ("leakage.png", 20)]),
    (SIM_CAPTION, [("simulator.webm", 60, 1.5)]),
    ("Limitations of HydroLoop v0", [("limitations.png", 25)]),
    ("Next steps for HydroLoop v1", [("next_steps.png", 25)]),
    ("Thank you", [("thanks.png", 10)]),
]


def caption_image(text: str) -> np.ndarray:
    """RGBA caption bar, 1920x96: translucent dark band with centred white text."""
    img = Image.new("RGBA", (W, 96), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = load_font(34)
    tw = d.textlength(text, font=f)
    pad = 36
    x0 = (W - tw) / 2 - pad
    d.rounded_rectangle([x0, 14, x0 + tw + 2 * pad, 82], radius=14, fill=(0, 0, 0, 190))
    d.text(((W - tw) / 2, 30), text, font=f, fill=(242, 242, 242, 255))
    return np.asarray(img)


def part_clip(entry):
    from moviepy import ImageClip, VideoFileClip, vfx

    name, seconds = entry[0], entry[1]
    path = V / name
    if not path.exists():
        raise FileNotFoundError(f"missing {path}: run the video/*.py generators first")
    if path.suffix.lower() == ".png":
        clip = ImageClip(str(path)).with_duration(seconds)
    else:
        start = entry[2] if len(entry) > 2 else 0
        src = VideoFileClip(str(path), audio=False)
        end = min(start + seconds, src.duration)
        clip = src.subclipped(start, end)
        if clip.duration < seconds - 0.05:  # hold the last frame if the recording is short
            clip = clip.with_effects([vfx.Freeze(t="end", freeze_duration=seconds - clip.duration)])
    clip = clip.resized((W, H)) if tuple(clip.size) != (W, H) else clip
    return clip.with_effects([vfx.FadeIn(0.3), vfx.FadeOut(0.3)])


def build(sections=SECTIONS):
    from moviepy import CompositeVideoClip, ImageClip, concatenate_videoclips, vfx

    out = []
    for caption, parts in sections:
        body = concatenate_videoclips([part_clip(p) for p in parts], method="compose")
        cap = ImageClip(caption_image(caption), transparent=True).with_duration(body.duration) \
            .with_position(("center", H - 96 - 8))
        sec = CompositeVideoClip([body, cap], size=(W, H)).with_duration(body.duration)
        out.append(sec.with_effects([vfx.FadeIn(FADE), vfx.FadeOut(FADE)]))
    return concatenate_videoclips(out, method="compose")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    try:
        video = build()
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"total length {video.duration:.1f} s")
    video.write_videofile(args.out, fps=FPS, codec="libx264", audio=False, preset="medium",
                          ffmpeg_params=["-crf", "20", "-pix_fmt", "yuv420p"], logger=None)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
