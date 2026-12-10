"""HydroLoop results viewer (Streamlit).

    streamlit run vision/results_viewer.py

Tabs
    Try the counter   run the OpenCV counter on a dataset image or an uploaded photo, with the v0,
                      tuned or custom settings, and see what it marks as fibres and fragments
    Dataset results   OpenCV vs YOLO on the dataset images, and why that test is not held-out
    Our own samples   the held-out comparison (vision/compare_own.py), once there are photos
    Live log          captures/hydroloop_log.csv from the live counter

Reads only files in the repo; nothing is uploaded anywhere. Set HYDROLOOP_CAPTURES to read
results from another folder.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hydroloop_counter as hc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CAPTURES = Path(os.environ.get("HYDROLOOP_CAPTURES", ROOT / "captures"))
DEMO_DIR = ROOT / "data" / "demo"
BEST_PARAMS = ROOT / "vision" / "best_params.json"
CREDIT = "Dataset: Roboflow Universe, CC BY 4.0 (Microplastics Detection Sediment, Hina)"
PRESETS = ["v0 (published)", "Tuned (vision/best_params.json)", "Custom"]
# Same colours as the video's comparison chart; truth in neutral grey.
COLOURS = {"Labels": "#a3a3a3", "Hand count": "#a3a3a3", "OpenCV": "#257de0", "Tuned": "#6a4ce2", "YOLO": "#f47230"}


# --------------------------------------------------------------------------- helpers (pure, tested)

def short_name(name: str) -> str:
    return name.split("_png")[0].split(".rf.")[0].split("_jpg")[0]


def read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else None


def preset_params(preset: str) -> hc.Params:
    if preset.startswith("Tuned") and BEST_PARAMS.exists():
        return hc.load_params(BEST_PARAMS)
    return hc.DEFAULT_PARAMS


def particle_table(particles: list[dict]) -> pd.DataFrame:
    rows = [hc.particle_json(p) for p in particles]
    if not rows:
        return pd.DataFrame(columns=["kind", "area_px", "length_px", "width_px", "aspect"])
    df = pd.DataFrame(rows)[["kind", "area_px", "length_px", "width_px", "aspect"]]
    return df.sort_values("area_px", ascending=False).reset_index(drop=True)


def demo_truth() -> dict[str, dict]:
    df = read_csv(DEMO_DIR / "ground_truth.csv")
    return {} if df is None else {r["filename"]: r for r in df.to_dict("records")}


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def count_chart(df: pd.DataFrame, truth_col: str, truth_name: str, methods: list[str]) -> None:
    """Grouped bars per image: truth first (grey), then each method in alphabetical order."""
    chart = df.set_index("image")[[truth_col] + [f"{m}_count" for m in methods]]
    chart.columns = [truth_name] + methods
    chart = chart[[truth_name] + sorted(methods)]  # Streamlit orders series alphabetically; match the colours
    st.bar_chart(chart, stack=False, color=[COLOURS.get(c, "#888888") for c in chart.columns])


# --------------------------------------------------------------------------- tabs

def tab_try() -> None:
    st.subheader("Run the counter on one image")
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Image", ["Dataset image", "Upload a photo"], horizontal=True, key="source")
        image, truth, is_dataset = None, None, False
        if source == "Dataset image":
            files = sorted(DEMO_DIR.glob("*.jpg"))
            if not files:
                st.warning("No dataset images in data/demo.")
                return
            choice = st.selectbox("Dataset image", files, format_func=lambda p: short_name(p.name), key="demo_img")
            image, truth, is_dataset = hc.read_image(choice), demo_truth().get(choice.name), True
        else:
            up = st.file_uploader("Photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key="upload")
            if up is not None:
                image = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        mode = st.radio("Mode", ["bright", "fluor"], horizontal=True, key="mode",
                        help="bright: dark particles on a light background. fluor: Nile Red stained particles.")
        preset = st.selectbox("Settings", PRESETS, key="preset")
        if preset.startswith("Tuned") and not BEST_PARAMS.exists():
            st.info("vision/best_params.json not found; using v0. Run `python vision/tune.py` to create it.")
        p = preset_params(preset)
        if preset == "Custom":
            p = replace(
                p,
                block=st.slider("Threshold block (px, odd)", 3, 101, p.block, 2, key="block"),
                c=float(st.slider("Threshold offset", 0, 30, int(p.c), key="c")),
                min_area=float(st.slider("Min area (px)", 0, 500, int(p.min_area), key="min_area")),
                fibre_aspect=float(st.slider("Fibre if length/width >=", 2.0, 10.0, float(p.fibre_aspect), 0.5,
                                             key="aspect")),
                fibre_shape=st.radio("Fibre shape", list(hc.FIBRE_SHAPES), index=hc.FIBRE_SHAPES.index(p.fibre_shape),
                                     horizontal=True, key="shape",
                                     help="rect: v0. skeleton: also counts curved fibres."),
            )
        with st.expander("Settings in use"):
            st.json(hc.params_dict(p))
    with right:
        if image is None:
            st.info("Upload a photo to run the counter on it. It stays on this computer.")
            return
        result, annotated = hc.analyse(image, mode, params=p)
        c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1])
        c1.metric("Suspected microplastics", result["count"])
        c2.metric("Fragments", result["fragments"])
        c3.metric("Fibres", result["fibres"])
        if truth:
            c4.metric("Labels", int(truth["total_labels"]),
                      help=f"{int(truth['fibre_labels'])} labelled fibres; labels include beads and films")
        st.image(bgr_to_rgb(annotated), width="stretch")
        st.caption("Green outlines: fragments. Blue outlines: fibres."
                   + (" " + CREDIT + ". Outlines are HydroLoop's own detections." if is_dataset else ""))
        with st.expander(f"Particles ({result['count']})"):
            st.dataframe(particle_table(hc.detect(image, mode, params=p)[0]), width="stretch")


def tab_dataset() -> None:
    st.subheader("OpenCV vs YOLO on the dataset images")
    st.warning("Not a held-out test: the dataset photographs a few slides many times, and YOLO was trained on "
               "near-copies of these images. See 'Why there is no fair test' below.")
    df = read_csv(CAPTURES / "method_comparison.csv")
    if df is None:
        st.info("Run `python vision/compare_methods.py` to create captures/method_comparison.csv.")
        return
    methods = [c[:-len("_count")] for c in df.columns if c.endswith("_count")]
    cols = st.columns(len(methods))
    for col, m in zip(cols, methods):
        agree = df[f"{m}_agreement_pct"].mean()
        mae = (df[f"{m}_count"] - df["labels"]).abs().mean()
        recall = 100 * df[f"{m}_fibres_found"].sum() / df["true_fibres"].sum() if df["true_fibres"].sum() else 0
        col.metric(f"{m} count agreement", f"{agree:.1f}%", help=f"MAE {mae:.1f} particles per image")
        col.caption(f"MAE {mae:.1f} · fibres classed as fibres {recall:.0f}%")
    count_chart(df.assign(image=df["image"].map(short_name)), "labels", "Labels", methods)
    st.caption(CREDIT)
    with st.expander("Table"):
        st.dataframe(df.assign(image=df["image"].map(short_name)), width="stretch")
    leak_path = CAPTURES / "leakage_check.json"
    if leak_path.exists():
        leak = json.loads(leak_path.read_text(encoding="utf-8"))
        v = leak["phash256_view"]
        st.markdown(f"**Why there is no fair test:** {v['test_within_threshold']} of {leak['test_images']} test "
                    f"images have a training/validation image within {v['nearest_train_valid']['max']} bits "
                    f"(perceptual hash of the lit view), while different photos are typically "
                    f"{v['test_vs_test']['median']:g} bits apart.")
    summary = CAPTURES / "RESULTS_SUMMARY.md"
    if summary.exists():
        with st.expander("Full results summary"):
            st.markdown(summary.read_text(encoding="utf-8"))


def tab_own() -> None:
    st.subheader("Held-out test: our own photos")
    df = read_csv(CAPTURES / "own_comparison.csv")
    if df is None:
        st.info("No photos yet. Add photos and hand counts to data/own/ (see data/own/README.md), then run "
                "`python vision/compare_own.py`.")
        return
    meta_path = CAPTURES / "own_comparison.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")).get("methods", {}) if meta_path.exists() else {}
    if meta.get("Tuned_in_sample"):
        st.warning("The Tuned settings were tuned on these photos, so the Tuned numbers are in-sample.")
    methods = [c[:-len("_count")] for c in df.columns if c.endswith("_count")]
    cols = st.columns(len(methods))
    for col, m in zip(cols, methods):
        col.metric(f"{m} count agreement", f"{df[f'{m}_agreement_pct'].mean():.1f}%")
        col.caption(f"MAE {(df[f'{m}_count'] - df['total']).abs().mean():.1f} · {meta.get(m, '')}")
    count_chart(df, "total", "Hand count", methods)
    st.dataframe(df, width="stretch")
    pick = st.selectbox("Photo", df["image"].tolist(), key="own_photo")
    side = CAPTURES / "video" / f"own_{Path(pick).stem}.png"
    if side.exists():
        st.image(bgr_to_rgb(hc.read_image(side)), width="stretch")


def tab_log() -> None:
    st.subheader("Live counter log")
    df = read_csv(CAPTURES / "hydroloop_log.csv")
    if df is None:
        st.info("No log yet. The live counter (`python vision/hydroloop_counter.py`) writes captures/hydroloop_log.csv.")
        return
    st.caption("Counts as logged by the counter, from whatever image or camera it was pointed at.")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].notna().sum() > 1:
        st.line_chart(df.set_index("timestamp")[["count", "fibres", "fragments"]])
    st.dataframe(df.drop(columns=["image_file"], errors="ignore"), width="stretch")


def main() -> None:
    st.set_page_config(page_title="HydroLoop results", layout="wide")
    st.title("HydroLoop v0 - results viewer")
    st.caption("Counts are **suspected microplastics**: the counter finds particles by shape and contrast and "
               "can't tell plastic from other particles without a stain (Nile Red, fluor mode).")
    tabs = st.tabs(["Try the counter", "Dataset results", "Our own samples", "Live log"])
    for tab, fn in zip(tabs, (tab_try, tab_dataset, tab_own, tab_log)):
        with tab:
            fn()


if __name__ == "__main__":
    main()
