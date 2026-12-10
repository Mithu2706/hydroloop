"""The voiceover script must fit the video it narrates and keep to the honesty rules."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "video" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ms = load("make_script")


def test_parts_are_contiguous_and_match_video_length():
    asm = load("assemble")
    video_s = sum(p[1] for _, parts in asm.SECTIONS for p in parts)
    assert ms.PARTS[0][0] == 0 and ms.PARTS[-1][1] == video_s
    for a, b in zip(ms.PARTS, ms.PARTS[1:]):
        assert a[1] == b[0]
    assert video_s <= 300  # eYIC limit: 5 minutes


def test_every_part_fits_its_slot():
    for start, end, title, _, text in ms.PARTS:
        assert ms.words(text) <= (end - start) * ms.WPS, title


def test_single_narrator_and_honesty_rules():
    md = ms.to_markdown()
    assert "**Mithuna:**" not in md and "**Monika" not in md and "All together" not in md
    text = " ".join(p[4] for p in ms.PARTS).lower()
    assert "simulat" in text and "suspected microplastics" in text
    yolo = " ".join(p[4] for p in ms.PARTS if p[2] in ("YOLO model", "Data leakage")).lower()
    assert "percent" not in yolo  # no YOLO accuracy figure
    assert "removal efficiency of" not in text
