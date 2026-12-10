"""Write the single-narrator voiceover script for hydroloop_v0_draft.mp4 as Markdown and PDF.

The script lives here as data, so captures/video/VOICEOVER_SCRIPT.md and VOICEOVER_SCRIPT.pdf always
match. Each part's time slot matches the sections in video/assemble.py; tests/test_script.py checks
that every part fits its slot at a technical-narration pace (WPS words per second).

    python video/make_script.py            # Markdown + PDF (PDF needs Playwright Chromium)
    python video/make_script.py --md-only
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "captures" / "video"
WPS = 2.5  # comfortable upper pace for clear technical narration

RULES = [
    'Say "suspected microplastics": thresholding is not plastic-specific.',
    'The ESP32 and pump are <b>simulated</b>. Never say "our system turned the pump on".',
    "No accuracy number for YOLO. The only accuracy figures are the OpenCV ones on 10 dataset images.",
    "No removal-efficiency number: there has been no real filter test yet.",
    "Turbidity: cloudier water <b>lowers</b> the sensor reading. Never say \"turbidity drops\" when the water gets dirtier.",
    "Speak about the ESP32 firmware in the future tense: it is not written yet.",
]

# (start_s, end_s, section, on screen, narration). Sections with sub-parts are split into several rows.
PARTS = [
    (0, 5, "Title", "title.png",
     "This is HydroLoop, from Team ArchiTechs: low-cost microplastic detection and interception."),
    (5, 30, "The problem", "problem.png",
     "A twenty-sixteen study estimated that an average domestic wash can shed over seven hundred thousand "
     "synthetic fibres. Laundries, hostels and textile units send these microplastics into drains, and they "
     "are rarely measured at the outlet. Counting them takes a microscope and hours of manual work. HydroLoop "
     "aims to count them automatically at the source, and filter when the count is high."),
    (30, 60, "System overview: what is built, simulated, planned", "pipeline.png",
     "HydroLoop is a closed loop: detect, decide, intercept, verify. Today, detection works in software: "
     "OpenCV counts suspected microplastics in images and splits them into fibres and fragments. The decision "
     "step is simulated: the count goes over Wi-Fi to an ESP32 simulator. Interception is planned: a "
     "relay-driven pump through one-millimetre, three-hundred and one-hundred-micron meshes. Verification will "
     "compare inlet and outlet counts to give removal efficiency."),
    (60, 90, "Detection: how the counter works", "detection.mp4",
     "Detection first. Each image is converted to grayscale and smoothed with a five-by-five Gaussian blur. "
     "An adaptive threshold over thirty-one-pixel neighbourhoods separates dark particles from an unevenly lit "
     "background. Opening and closing remove specks and fill gaps. Each shape between fifteen and fifty "
     "thousand pixels in area is counted. If its tightest rotated rectangle is at least four times longer than "
     "wide, it is a fibre, in blue; otherwise a fragment, in green."),
    (90, 108, "Detection: three examples", "side_by_side_20 / 375-c / 50.png",
     "Image twenty: seventeen counted, seventeen labelled, yet only two "
     "of its six fibres were classed as fibres. Image three-seventy-five-C: nineteen against twenty. Image "
     "fifty: nineteen against seventeen."),
    (108, 120, "Detection: result", "summary_chart.png",
     "Across ten images: eighty-two percent average count agreement, a mean absolute error of two point six "
     "particles, and we over-count in eight of ten."),
    (120, 140, "YOLO model", "yolo_example.png",
     "We also fine-tuned a COCO-pretrained YOLOv8 nano in Colab, for up to fifty epochs at six-forty pixels, "
     "on four classes: fibre, film, fragment and pellet. We exported it to ONNX for a Raspberry Pi in version "
     "one. But we are deliberately not reporting its accuracy."),
    (140, 160, "Data leakage", "leakage.png",
     "Here's why. We fingerprinted every image with a perceptual hash. All fifty-five test images sit within "
     "two bits of a training or validation image, median zero, while different photos are about eight bits "
     "apart. Any test score would measure memory, not generalisation."),
    (160, 172, "ESP32 simulator: setup", "simulator.webm (0-12 s)",
     "The ESP32 and pump are not built yet, so we wrote a firmware simulator that accepts the same HTTP "
     "request our counter sends. The counts here are scripted."),
    (172, 190, "ESP32 simulator: pump on (about 2:52)", "simulator.webm (12-30 s)",
     "There: the count reaches ten, so the simulated pump switches on. The rule is a count of ten or more, "
     "under thirty seconds old, or a turbidity sensor reading fifteen percent below its clean-water baseline. "
     "Cloudier water lowers that reading."),
    (190, 198, "ESP32 simulator: the trigger", "simulator.webm (30-38 s)",
     "Here the simulated drop peaks near eleven percent, so the particle count is the trigger."),
    (198, 220, "ESP32 simulator: pump off (about 3:18)", "simulator.webm (38-60 s)",
     "Now the count falls below ten, and the pump switches off: one cycle, twenty-five seconds. Once on, the "
     "pump always runs at least fifteen seconds to prevent rapid relay cycling; our automated tests cover that "
     "case. Every switch is logged with its reason. Next, we will port this logic to the ESP32 firmware."),
    (220, 245, "Limitations", "limitations.png",
     "Our limitations. Ten images, roughly four distinct scenes, one microscope, and one setting adjusted "
     "while viewing them, so these are not held-out results. Only a quarter of fibres are classed as fibres, "
     "and translucent films and beads are mostly missed. Thresholding cannot tell plastic from sand, and our "
     "finest mesh, one hundred microns, would pass many laundry fibres."),
    (245, 270, "Next steps: version one", "next_steps.png",
     "Version one addresses these. Nile Red dye makes most plastics glow under blue light, separating them "
     "from sand, though natural organic matter can also stain, so we'll cross-check by microscope. We'll "
     "filter half a litre through a twenty-five micron disc, add a fibre cartridge, test on our own "
     "hand-counted samples, and build the real, solar-powered ESP32 loop, measuring removal efficiency."),
    (270, 280, "Thank you", "thanks.png",
     "Detection works on images, the control logic is tested in simulation, and hardware is next. Thank you "
     "to our mentor, P Preetha."),
]

TIPS = [
    "Record in one take per section in a quiet room, phone about 20 cm away; voice memo quality is fine.",
    "Play the draft video muted while you read, and start each section on its time.",
    "Numbers are written as words so they are read the same way every take.",
    "If a line runs long, cut words; don't speed up. Pause briefly at each fade.",
    "The dataset credit is on screen; it doesn't need to be read out.",
]


def words(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9'\-]+", text))


def mmss(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def total_words() -> int:
    return sum(words(p[4]) for p in PARTS)


def to_markdown() -> str:
    out = ["# HydroLoop v0: voiceover script (single narrator)", "",
           f"Matches `captures/video/hydroloop_v0_draft.mp4` ({mmss(PARTS[-1][1])}). One speaker throughout. "
           f"{total_words()} words at about {WPS} words per second. Generated by `video/make_script.py`; "
           "edit the script there, not here.", "", "Ground rules (so nothing overclaims):"]
    out += [f"- {re.sub(r'</?b>', '**', r)}" for r in RULES]
    out += ["", "---", ""]
    for start, end, title, screen, text in PARTS:
        out += [f"## {mmss(start)} – {mmss(end)} · {title} ({end - start} s)",
                f"*On screen: {screen} · {words(text)} words*", "", f"> {text}", ""]
    out += ["---", "", "### Recording tips"] + [f"- {t}" for t in TIPS] + [""]
    return "\n".join(out)


def to_html() -> str:
    e = html.escape
    rows = []
    for start, end, title, screen, text in PARTS:
        n, slot = words(text), end - start
        rows.append(f"""
<section>
  <div class="head"><span class="time">{mmss(start)} – {mmss(end)}</span><h2>{e(title)}</h2>
    <span class="meta">{slot} s · {n} words</span></div>
  <div class="screen">On screen: {e(screen)}</div>
  <p>{e(text)}</p>
</section>""")
    rules = "".join(f"<li>{r}</li>" for r in RULES)
    tips = "".join(f"<li>{e(t)}</li>" for t in TIPS)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 16mm 16mm 18mm; }}
body {{ font-family: Arial, Helvetica, sans-serif; color: #1b1f27; font-size: 10.5pt; line-height: 1.45; }}
h1 {{ font-size: 21pt; margin: 0 0 2pt; }}
.sub {{ color: #5a6170; font-size: 10pt; margin-bottom: 10pt; }}
.facts {{ display: flex; gap: 8pt; margin-bottom: 10pt; }}
.facts div {{ flex: 1; border: 1px solid #d6dae2; border-radius: 6pt; padding: 6pt 9pt; }}
.facts b {{ display: block; font-size: 13pt; }}
.facts span {{ color: #5a6170; font-size: 8.5pt; text-transform: uppercase; letter-spacing: .5pt; }}
.rules {{ background: #fff6e0; border-left: 4pt solid #e0a100; padding: 6pt 10pt; margin-bottom: 12pt; }}
.rules ul, .tips ul {{ margin: 3pt 0 0 14pt; padding: 0; }}
.rules li, .tips li {{ margin: 1pt 0; }}
section {{ break-inside: avoid; border-top: 1px solid #d6dae2; padding: 8pt 0 6pt; }}
.head {{ display: flex; align-items: baseline; gap: 10pt; }}
.time {{ font-family: Menlo, Consolas, monospace; font-size: 10pt; background: #e7f0fc; color: #0c447c;
         padding: 1pt 6pt; border-radius: 4pt; white-space: nowrap; }}
h2 {{ font-size: 12.5pt; margin: 0; flex: 1; }}
.meta {{ color: #5a6170; font-size: 9pt; white-space: nowrap; }}
.screen {{ color: #5a6170; font-size: 9pt; font-style: italic; margin: 3pt 0 4pt; }}
p {{ font-size: 12.5pt; line-height: 1.55; margin: 0; }}
.tips {{ border-top: 1px solid #d6dae2; padding-top: 8pt; margin-top: 4pt; font-size: 9.5pt; }}
</style></head><body>
<h1>HydroLoop v0 · Voiceover script</h1>
<div class="sub">Team ArchiTechs · eYIC#1549 · single narrator · matches hydroloop_v0_draft.mp4</div>
<div class="facts">
  <div><span>Length</span><b>{mmss(PARTS[-1][1])}</b></div>
  <div><span>Sections</span><b>{len(PARTS)}</b></div>
  <div><span>Words</span><b>{total_words()}</b></div>
  <div><span>Pace</span><b>≤ {WPS} words/s</b></div>
</div>
<div class="rules"><b>Ground rules (so nothing overclaims)</b><ul>{rules}</ul></div>
{''.join(rows)}
<div class="tips"><b>Recording tips</b><ul>{tips}</ul></div>
</body></html>"""


def write_pdf(html_text: str, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html_text, wait_until="load")
        page.pdf(path=str(out), format="A4", print_background=True, display_header_footer=True,
                 header_template="<span></span>",
                 footer_template="<div style='font-size:8px;color:#888;width:100%;text-align:center'>"
                                 "HydroLoop v0 voiceover · page <span class='pageNumber'></span> of "
                                 "<span class='totalPages'></span></div>",
                 margin={"top": "16mm", "bottom": "18mm", "left": "16mm", "right": "16mm"})
        browser.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--md-only", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "VOICEOVER_SCRIPT.md").write_text(to_markdown(), encoding="utf-8")
    print(f"wrote {out / 'VOICEOVER_SCRIPT.md'}")
    if not args.md_only:
        write_pdf(to_html(), out / "VOICEOVER_SCRIPT.pdf")
        print(f"wrote {out / 'VOICEOVER_SCRIPT.pdf'}")
    for start, end, title, _, text in PARTS:
        n, cap = words(text), (end - start) * WPS
        print(f"  {mmss(start)}-{mmss(end)}  {n:3d}/{cap:5.1f} words  {'OVER ' if n > cap else ''}{title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
