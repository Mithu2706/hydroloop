"""Render the HydroLoop v0 video slides (1920x1080 PNG) into captures/video/.

Slides are HTML rendered with Playwright/Chromium (Arial, dark theme). All numbers come from the
result files in captures/, never typed in by hand. Existing slides are kept unless --force.

    python video/make_slides.py
    python video/make_slides.py --force
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vision"))
import hydroloop_counter as hc  # noqa: E402

CAPTURES = ROOT / "captures"
OUT = CAPTURES / "video"
DEMO = ROOT / "data" / "demo"
W, H = 1920, 1080
SIDE_BY_SIDE = ["20", "375-c", "50"]  # demo images shown side by side (short names)

TEAM = ["Mithuna", "Monika", "Sibisakthivel", "Vikash"]
CREDIT = ('Microscope images: "Microplastics Detection Sediment" by Hina, Roboflow Universe, CC BY 4.0')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body { width: 1920px; height: 1080px; background: #0f1115; color: #f2f2f2;
       font-family: Arial, Helvetica, sans-serif; overflow: hidden; }
.slide { position: absolute; inset: 0 0 110px 0; padding: 80px 110px 0; }
.kicker { font-size: 30px; letter-spacing: 4px; text-transform: uppercase; color: #6aabf1; margin-bottom: 18px; }
h1 { font-size: 76px; line-height: 1.1; font-weight: bold; }
h2 { font-size: 64px; line-height: 1.15; margin-bottom: 40px; }
p, li { font-size: 40px; line-height: 1.45; color: #e6e6e6; }
.muted { color: #9aa3b2; }
.small { font-size: 26px; color: #9aa3b2; }
ul { list-style: none; }
li { padding-left: 56px; position: relative; margin-bottom: 26px; }
li::before { content: ""; position: absolute; left: 6px; top: 22px; width: 18px; height: 18px;
             border-radius: 50%; background: #338ced; }
.card { background: #181b22; border: 1px solid #2a2f3a; border-radius: 22px; padding: 34px 40px; }
.amber { color: #fbb315; } .green { color: #0aac23; } .blue { color: #6aabf1; }
img { display: block; }
"""


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def img_uri(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def page(body: str) -> str:
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def short(name: str) -> str:
    return name.split("_png")[0].split(".rf.")[0].split("_jpg")[0]


def plural(n, word: str) -> str:
    return f"{n} {word}{'' if int(n) == 1 else 's'}"


# --------------------------------------------------------------------------- data

def opencv_results() -> dict:
    """Per-image OpenCV vs labels from compare.py output, plus fragments/fibres from batch_results."""
    comp = {short(r["image"]): r for r in read_csv(CAPTURES / "comparison.csv")}
    batch = {short(Path(r["image"].replace("\\", "/")).name): r for r in read_csv(CAPTURES / "batch_results.csv")}
    for k, r in comp.items():
        r.update({"fragments_det": batch[k]["fragments"], "fibres_det": batch[k]["fibres"]})
    return comp


def overall(comp: dict) -> tuple[float, float]:
    rows = list(comp.values())
    agree = sum(float(r["agreement_pct"]) for r in rows) / len(rows)
    mae = sum(int(r["abs_error"]) for r in rows) / len(rows)
    return round(agree, 1), round(mae, 1)


def fibre_recall() -> float | None:
    p = CAPTURES / "method_comparison.csv"
    if not p.exists():
        return None
    rows = read_csv(p)
    tot = sum(int(r["true_fibres"]) for r in rows)
    return round(100 * sum(int(r["OpenCV_fibres_found"]) for r in rows) / tot) if tot else None


def demo_path(short_name: str) -> Path:
    return next(p for p in DEMO.glob("*.jpg") if short(p.name) == short_name)


def contours_only(image: np.ndarray) -> tuple[np.ndarray, list]:
    """OpenCV detections drawn without the header box (detection logic unchanged)."""
    particles, _ = hc.detect(image)
    return hc.annotate(image, particles), particles


# --------------------------------------------------------------------------- slides

def slide_title() -> str:
    return page("""
<div class="slide" style="display:flex;flex-direction:column;justify-content:center;padding-bottom:40px">
  <div class="kicker">eYIC 2026 &middot; v0 draft</div>
  <h1 style="font-size:150px;letter-spacing:2px">HydroLoop</h1>
  <p style="font-size:56px;margin-top:24px">Solar-Powered Microplastic Detection &amp; Interception</p>
  <div style="width:220px;height:6px;background:#338ced;border-radius:3px;margin:56px 0 40px"></div>
  <p style="font-size:42px">Team ArchiTechs &middot; eYIC#1549</p>
  <p class="muted" style="font-size:32px;margin-top:14px">""" + " &middot; ".join(TEAM) + """</p>
</div>""")


def slide_problem() -> str:
    return page("""
<div class="slide">
  <div class="kicker">The problem</div>
  <h2>Microplastics are in our water,<br>and we can't see them</h2>
  <ul style="max-width:1500px">
    <li>Microplastics are plastic pieces <b>smaller than 5 mm</b>: fibres from clothes, fragments of
        broken packaging, beads and films.</li>
    <li>They are found in rivers, lakes, the sea and drinking water.</li>
    <li>Counting them today usually means a <b>lab microscope and hours of manual counting</b>.</li>
    <li>We want a <b>low-cost, automatic</b> way to spot them in flowing water <b>and act on it</b>.</li>
  </ul>
</div>""")


def slide_pipeline() -> str:
    def box(title, sub, status, colour):
        return (f"<div class='card' style='width:300px;height:250px;display:flex;flex-direction:column;"
                f"justify-content:space-between;border-top:6px solid {colour}'>"
                f"<div><div style='font-size:36px;font-weight:bold'>{title}</div>"
                f"<div class='small' style='font-size:25px;margin-top:12px;line-height:1.35'>{sub}</div></div>"
                f"<div style='font-size:24px;color:{colour};font-weight:bold'>{status}</div></div>")

    arrow = "<div style='font-size:60px;color:#5a606b;margin:0 10px'>&#10142;</div>"
    built, sim, plan = "#0aac23", "#6aabf1", "#fbb315"
    row = arrow.join([
        box("Water sample", "Particles caught on a white filter", "PLANNED RIG", plan),
        box("Camera", "Phone / USB camera, top-down", "SOFTWARE READY", built),
        box("OpenCV counter", "Finds particles, splits fragments &amp; fibres", "WORKING ON IMAGES", built),
        box("ESP32", "Gets the count over Wi-Fi: /count?n=", "SIMULATED", sim),
        box("Pump / filter", "ON above a threshold, OFF when clean", "PLANNED", plan),
    ])
    return page(f"""
<div class="slide">
  <div class="kicker">How HydroLoop works</div>
  <h2 style="margin-bottom:56px">See the particles &rarr; count them &rarr; act on the count</h2>
  <div style="display:flex;align-items:center">{row}</div>
  <div class="card" style="margin-top:56px;display:flex;gap:60px;align-items:center;padding:28px 40px">
    <div style="font-size:36px"><b class="amber">&#9728; Solar panel + battery</b>
      <span class="muted">(planned) to power the ESP32 and pump off-grid</span></div>
  </div>
  <p class="small" style="margin-top:28px">
    <span class="green">&#9632; software (tested on images, not yet on a live camera)</span> &nbsp;&nbsp;
    <span class="blue">&#9632; simulated</span> &nbsp;&nbsp;
    <span class="amber">&#9632; planned / hardware being sourced</span></p>
</div>""")


def slide_side_by_side(name: str, comp: dict) -> str:
    img = hc.read_image(demo_path(name))
    annotated, _ = contours_only(img)
    r = comp[name]
    stats = (f"Dataset labels: <b>{r['true_count']}</b> &nbsp;&middot;&nbsp; OpenCV count: <b>{r['detected_count']}</b>"
             f" &nbsp;&middot;&nbsp; <span style='color:#0aac23'>{plural(r['fragments_det'], 'fragment')}</span>"
             f" &nbsp;&middot;&nbsp; <span style='color:#6aabf1'>{plural(r['fibres_det'], 'fibre')}</span>")
    return page(f"""
<div class="slide" style="padding-top:60px">
  <div class="kicker">Detection &middot; demo image {name}</div>
  <div style="display:flex;gap:40px;margin-top:10px">
    <div><p class="muted" style="font-size:30px;margin-bottom:14px">Microscope image</p>
      <img src="{img_uri(img)}" style="width:690px;height:690px;border-radius:14px"></div>
    <div><p class="muted" style="font-size:30px;margin-bottom:14px">OpenCV detections
      (<span style="color:#0aac23">green = fragment</span>, <span style="color:#6aabf1">blue = fibre</span>)</p>
      <img src="{img_uri(annotated)}" style="width:690px;height:690px;border-radius:14px"></div>
    <div class="card" style="flex:1;margin-top:54px;display:flex;flex-direction:column;justify-content:center;gap:30px">
      <div><div class="small">Labels</div><div style="font-size:110px;font-weight:bold">{r['true_count']}</div></div>
      <div><div class="small">OpenCV</div><div style="font-size:110px;font-weight:bold;color:#6aabf1">{r['detected_count']}</div></div>
    </div>
  </div>
  <p style="font-size:30px;margin-top:24px">{stats}</p>
</div>""")


def slide_summary(comp: dict) -> str:
    agree, mae = overall(comp)
    rec = fibre_recall()
    rows = sorted(comp.values(), key=lambda r: short(r["image"]))
    ymax = max(max(int(r["true_count"]), int(r["detected_count"])) for r in rows) + 3
    cw, ch, left, bottom = 1060, 520, 60, 60
    gw = (cw - left) / len(rows)
    bars = ""
    for i, r in enumerate(rows):
        for j, (key, colour) in enumerate((("true_count", "#a3a3a3"), ("detected_count", "#338ced"))):
            v = int(r[key])
            bh = v / ymax * (ch - bottom - 20)
            x = left + i * gw + gw * 0.14 + j * gw * 0.36
            y = ch - bottom - bh
            bars += (f"<rect x='{x:.1f}' y='{y:.1f}' width='{gw * 0.34:.1f}' height='{bh:.1f}' rx='4' fill='{colour}'/>"
                     f"<text x='{x + gw * 0.17:.1f}' y='{y - 8:.1f}' fill='#9aa3b2' font-size='20' text-anchor='middle'>{v}</text>")
        bars += (f"<text x='{left + i * gw + gw / 2:.1f}' y='{ch - bottom + 34}' fill='#e6e6e6' font-size='22' "
                 f"text-anchor='middle'>{short(r['image'])}</text>")
    grid = "".join(f"<line x1='{left}' x2='{cw}' y1='{ch - bottom - v / ymax * (ch - bottom - 20):.1f}' "
                   f"y2='{ch - bottom - v / ymax * (ch - bottom - 20):.1f}' stroke='#2a2f3a'/>" for v in range(0, ymax, 5))
    rec_txt = (f"<div class='card' style='padding:26px 34px'><div class='small'>Fibres found as fibres</div>"
               f"<div style='font-size:64px;font-weight:bold;color:#fbb315'>{rec}%</div>"
               f"<div class='small'>our weakest point, next to improve</div></div>") if rec is not None else ""
    return page(f"""
<div class="slide" style="padding-top:60px">
  <div class="kicker">OpenCV counter vs expert labels</div>
  <h2 style="font-size:54px;margin-bottom:30px">10 labelled microscope images from a public dataset</h2>
  <div style="display:flex;gap:50px">
    <div style="display:flex;flex-direction:column;gap:26px;width:520px">
      <div class="card"><div class="small">Count agreement</div>
        <div style="font-size:120px;font-weight:bold;color:#6aabf1">{agree:.1f}%</div></div>
      <div class="card"><div class="small">Mean absolute error</div>
        <div style="font-size:90px;font-weight:bold">{mae:.1f}</div>
        <div class="small" style="font-size:28px">particles off per image, on average</div></div>
      {rec_txt}
    </div>
    <div class="card" style="flex:1;padding:26px 30px">
      <p style="font-size:28px;margin-bottom:6px"><span style="color:#a3a3a3">&#9632;</span> Dataset labels
         &nbsp;&nbsp; <span style="color:#338ced">&#9632;</span> OpenCV count</p>
      <svg width="{cw}" height="{ch}">{grid}{bars}</svg>
    </div>
  </div>
  <p class="small" style="margin-top:18px;font-size:22px">Agreement = max(0, 1 &minus; |detected &minus; labels| / labels),
     averaged. The OpenCV counter was never trained on these images. {CREDIT}.</p>
</div>""")


def slide_yolo() -> str:
    pick = next((p for p in sorted((CAPTURES / "yolo").glob("*_yolo.png")) if short(p.name) == "375-c"), None)
    img = f"<img src='{data_uri(pick)}' style='width:760px;height:760px;border-radius:14px'>" if pick else ""
    return page(f"""
<div class="slide" style="padding-top:60px">
  <div class="kicker">Second method: deep learning</div>
  <div style="display:flex;gap:60px;align-items:flex-start">
    {img}
    <div style="flex:1">
      <h2 style="font-size:58px">Trained YOLOv8n &ndash;<br>held-out testing in progress</h2>
      <ul>
        <li>A small object-detection model, trained in Google Colab on the same public dataset.</li>
        <li>Learns four types: fibre, film, fragment, pellet.</li>
        <li class="amber" style="color:#fbb315">We are <b>not</b> quoting its accuracy yet: see next slide.</li>
        <li>Next: test it on samples we collect ourselves.</li>
      </ul>
    </div>
  </div>
</div>""")


def leakage_pair() -> np.ndarray | None:
    """A test image next to its near-identical training image (256-bit view hash)."""
    try:
        import check_leakage as cl
    except ImportError:
        return None
    ds = ROOT / "data" / "raw" / "hina-sediment"
    test = cl.split_images(ds, "test")
    ref = cl.split_images(ds, "train")
    if not test or not ref:
        return None
    t = test[3]
    th = cl.view_hash(t)
    best = min(ref, key=lambda r: th - cl.view_hash(r))
    a = cv2.resize(hc.read_image(t), (560, 560))
    b = cv2.resize(hc.read_image(best), (560, 560))
    return np.hstack([a, np.full((560, 30, 3), 15, np.uint8), b])


def slide_leakage() -> str:
    leak_path = CAPTURES / "leakage_check.json"
    leak = json.loads(leak_path.read_text(encoding="utf-8")) if leak_path.exists() else None
    n = leak["test_images"] if leak else "?"
    k = leak["phash256_view"]["test_within_threshold"] if leak else "?"
    pair = leakage_pair()
    pair_html = (f"<img src='{img_uri(pair)}' style='width:1150px;border-radius:14px'>"
                 "<div style='display:flex;width:1150px;justify-content:space-around;margin-top:10px'>"
                 "<span class='small' style='font-size:28px'>Test image</span>"
                 "<span class='small' style='font-size:28px'>Training image</span></div>") if pair is not None else ""
    return page(f"""
<div class="slide" style="padding-top:60px">
  <div class="kicker">Why we don't quote AI accuracy yet</div>
  <h2 style="font-size:56px;margin-bottom:30px">The dataset's test images are copies of its training images</h2>
  <div style="display:flex;gap:50px;align-items:flex-start">
    <div>{pair_html}</div>
    <div class="card" style="flex:1">
      <div style="font-size:120px;font-weight:bold;color:#fbb315">{k}/{n}</div>
      <p style="font-size:34px">test images have a near-identical image in the training set
         (perceptual-hash check).</p>
      <p class="muted" style="font-size:30px;margin-top:24px">Same slide, same particles. A model tested on these
         is being tested on what it memorised.</p>
    </div>
  </div>
</div>""")


def slide_limitations() -> str:
    return page("""
<div class="slide">
  <div class="kicker">Limitations &middot; being honest</div>
  <h2>What v0 can't do yet</h2>
  <ul style="max-width:1600px">
    <li>Tested on only <b>10 microscope images</b> (about 4 distinct scenes) from one public dataset.</li>
    <li>OpenCV finds only about <b>1 in 4 fibres</b> as fibres, and misses many see-through beads and films.</li>
    <li>It counts <b>"suspected" microplastics</b>: it can't yet tell plastic from sand or natural fibres.</li>
    <li>The ESP32 and pump are <b>simulated</b>; the hardware is being sourced.</li>
    <li>The AI model has <b>no fair test result</b> yet.</li>
  </ul>
</div>""")


def slide_next() -> str:
    def step(title, sub):
        return (f"<div class='card' style='flex:1;border-top:6px solid #338ced'><div style='font-size:40px;font-weight:bold'>"
                f"{title}</div><p style='font-size:30px;margin-top:16px' class='muted'>{sub}</p></div>")
    return page(f"""
<div class="slide">
  <div class="kicker">Next steps &middot; HydroLoop v1</div>
  <h2 style="margin-bottom:60px">From working software to a working loop</h2>
  <div style="display:flex;gap:34px">
    {step("Nile Red staining", "Most plastics glow orange under blue light, unlike sand. Organic matter can stain too, so we cross-check by microscope (fluor mode is ready in the code).")}
    {step("Own-sample testing", "Photograph and hand-count our own water samples: the fair test for both OpenCV and the AI model.")}
    {step("Real ESP32 loop", "Write and flash the ESP32 firmware, connect the real pump and filter, and close the detect &rarr; act loop.")}
    {step("Solar power", "Run the ESP32 and pump from a solar panel and battery, so HydroLoop works off-grid.")}
  </div>
</div>""")


def slide_thanks() -> str:
    return page(f"""
<div class="slide" style="display:flex;flex-direction:column;justify-content:center;align-items:center;text-align:center">
  <h1 style="font-size:130px">Thank you</h1>
  <p style="font-size:48px;margin-top:40px">Special thanks to our mentor <b>P Preetha</b></p>
  <p class="muted" style="font-size:36px;margin-top:30px">Team ArchiTechs &middot; eYIC#1549 &middot; {" &middot; ".join(TEAM)}</p>
  <p class="small" style="margin-top:60px">{CREDIT}</p>
</div>""")


# --------------------------------------------------------------------------- render

def build_slides() -> dict[str, callable]:
    comp = opencv_results()
    slides = {
        "title.png": slide_title, "problem.png": slide_problem, "pipeline.png": slide_pipeline,
        "summary_chart.png": lambda: slide_summary(comp), "yolo_example.png": slide_yolo,
        "leakage.png": slide_leakage, "limitations.png": slide_limitations,
        "next_steps.png": slide_next, "thanks.png": slide_thanks,
    }
    for name in SIDE_BY_SIDE:
        slides[f"side_by_side_{name}.png"] = (lambda n: lambda: slide_side_by_side(n, comp))(name)
    return slides


def render(force: bool = False) -> list[Path]:
    from playwright.sync_api import sync_playwright

    OUT.mkdir(parents=True, exist_ok=True)
    made = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": W, "height": H})
        for name, build in build_slides().items():
            path = OUT / name
            if path.exists() and not force:
                print(f"keep  {path.name}")
                continue
            pg.set_content(build(), wait_until="load")
            pg.screenshot(path=str(path), full_page=False)
            made.append(path)
            print(f"wrote {path.name}")
        browser.close()
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="re-render slides that already exist")
    args = ap.parse_args(argv)
    render(args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
