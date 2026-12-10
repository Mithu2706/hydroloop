"""Smoke tests for the Streamlit results viewer (runs the app headless with Streamlit's AppTest)."""
import csv
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import results_viewer as rv

APP = str(Path(rv.__file__))


def run(monkeypatch, captures=None):
    if captures is not None:
        monkeypatch.setenv("HYDROLOOP_CAPTURES", str(captures))
    return AppTest.from_file(APP, default_timeout=120).run()


def metrics(at):
    return {m.label: m.value for m in at.metric}


def test_viewer_runs_on_repo_results(monkeypatch):
    at = run(monkeypatch)
    assert not at.exception
    m = metrics(at)
    assert {"Suspected microplastics", "Fragments", "Fibres", "Labels"} <= set(m)
    assert "OpenCV count agreement" in m
    assert any("Not a held-out test" in w.value for w in at.warning)


@pytest.mark.parametrize("preset", rv.PRESETS)
def test_presets(monkeypatch, preset):
    at = run(monkeypatch)
    at.selectbox(key="preset").set_value(preset).run()
    if preset == "Custom":
        at.radio(key="shape").set_value("skeleton").run()
        at.slider(key="min_area").set_value(100).run()
    assert not at.exception
    assert int(metrics(at)["Suspected microplastics"]) >= 0


def test_empty_captures_show_instructions(monkeypatch, tmp_path):
    at = run(monkeypatch, tmp_path)
    assert not at.exception
    text = " ".join(i.value for i in at.info)
    assert "compare_methods.py" in text and "compare_own.py" in text and "No log yet" in text


def test_own_results_and_log(monkeypatch, tmp_path):
    rows = [{"image": "s1.jpg", "total": 10, "fibres": 3, "fragments": 7, "OpenCV_count": 12,
             "OpenCV_agreement_pct": 80.0, "OpenCV_fibres": 1, "OpenCV_fragments": 11, "OpenCV_fibres_found": 1},
            {"image": "s2.jpg", "total": 5, "fibres": 0, "fragments": 5, "OpenCV_count": 5,
             "OpenCV_agreement_pct": 100.0, "OpenCV_fibres": 0, "OpenCV_fragments": 5, "OpenCV_fibres_found": 0}]
    with (tmp_path / "own_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "own_comparison.json").write_text(json.dumps({"methods": {"OpenCV": "v0 settings"}}))
    (tmp_path / "hydroloop_log.csv").write_text(
        "timestamp,event,mode,raw_count,baseline,count,fragments,fibres,inlet,outlet,removal_efficiency_pct,"
        "esp32_status,image_file\n2026-12-10T10:00:00,live,bright,4,0,4,3,1,,,,disabled,x.png\n"
        "2026-12-10T10:00:03,live,bright,6,0,6,4,2,,,,disabled,y.png\n")
    at = run(monkeypatch, tmp_path)
    assert not at.exception
    assert metrics(at)["OpenCV count agreement"] == "90.0%"


def test_helpers():
    assert rv.short_name("230-b_png_jpg.rf.98.jpg") == "230-b"
    assert rv.preset_params("v0 (published)") == rv.hc.DEFAULT_PARAMS
    assert list(rv.particle_table([]).columns) == ["kind", "area_px", "length_px", "width_px", "aspect"]
