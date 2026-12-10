import csv
import json

import cv2
import numpy as np
import pytest

import hydroloop_counter as hc
from make_synthetic import DEMO_DIR, EXPECTED, make_all


@pytest.fixture(scope="session")
def images():
    """Regenerate data/demo/synthetic_*.png and load them."""
    paths = make_all(DEMO_DIR)
    return {name: hc.read_image(path) for name, path in paths.items()}


# --------------------------------------------------------------- counts and classification

@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_exact_counts(images, name):
    particles, _ = hc.detect(images[name])
    exp = EXPECTED[name]
    assert hc.split_counts(particles) == (exp["fragments"], exp["fibres"])
    assert len(particles) == exp["fragments"] + exp["fibres"]


def test_fibres_are_elongated_and_fragments_are_not(images):
    for name in EXPECTED:
        particles, _ = hc.detect(images[name])
        for p in particles:
            if p["kind"] == "fibre":
                assert p["aspect"] >= hc.FIBRE_ASPECT
            else:
                assert p["aspect"] < hc.FIBRE_ASPECT


def test_oval_fragments_stay_fragments(images):
    particles, _ = hc.detect(images["synthetic_1_fragments.png"])
    assert all(p["kind"] == "fragment" for p in particles)
    assert max(p["aspect"] for p in particles) > 1.5  # the ellipses really are elongated


def test_blank_image_has_no_particles():
    blank = np.full((240, 320, 3), 235, np.uint8)
    particles, mask = hc.detect(blank)
    assert particles == []
    assert mask.max() == 0


def test_split_counts_on_plain_dicts():
    ps = [{"kind": "fibre"}, {"kind": "fragment"}, {"kind": "fragment"}]
    assert hc.split_counts(ps) == (2, 1)
    assert hc.split_counts([]) == (0, 0)


def test_unknown_mode_raises(images):
    with pytest.raises(ValueError):
        hc.detect(images["synthetic_1_fragments.png"], mode="uv")


# --------------------------------------------------------------- area filtering

def test_min_area_filters_small_fragments(images):
    img = images["synthetic_3_mixed.png"]
    exp = EXPECTED["synthetic_3_mixed.png"]
    particles, _ = hc.detect(img, min_area=100)
    assert hc.split_counts(particles) == (exp["fragments"] - exp["small_fragments"], exp["fibres"])
    assert all(p["area_px"] >= 100 for p in particles)


def test_max_area_filters_large_particles(images):
    img = images["synthetic_3_mixed.png"]
    exp = EXPECTED["synthetic_3_mixed.png"]
    particles, _ = hc.detect(img, max_area=100)
    assert hc.split_counts(particles) == (exp["small_fragments"], 0)


def test_min_area_above_everything_gives_zero(images):
    particles, _ = hc.detect(images["synthetic_3_mixed.png"], min_area=10_000)
    assert particles == []


# --------------------------------------------------------------- microscope view edge

def _microscope_view(n_fragments=5, n_fibres=3):
    """Black frame with a lit oval view running off the bottom edge, plus known particles."""
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.ellipse(img, (320, 300), (300, 230), 0, 0, 360, (200, 210, 220), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (9, 9), 0)  # soft edge like a real eyepiece
    for i in range(n_fragments):
        cv2.circle(img, (180 + 70 * i, 230), 7, (40, 40, 40), -1, cv2.LINE_AA)
    for i in range(n_fibres):
        x = 200 + 110 * i
        cv2.line(img, (x, 330), (x + 50, 360), (40, 40, 40), 5, cv2.LINE_AA)
    return img


def test_microscope_edge_is_not_counted():
    particles, mask = hc.detect(_microscope_view())
    assert hc.split_counts(particles) == (5, 3)
    assert mask[5, 5] == 0 and mask[470, 5] == 0  # dark corners stay empty


def test_no_view_mask_shows_the_edge_artifact():
    """Without the view mask the lit/dark boundary is detected as an extra particle."""
    with_mask, _ = hc.detect(_microscope_view())
    without, _ = hc.detect(_microscope_view(), ignore_outside_view=False)
    assert len(without) > len(with_mask)


def test_view_mask_not_used_on_evenly_lit_frames(images):
    gray = cv2.cvtColor(images["synthetic_3_mixed.png"], cv2.COLOR_BGR2GRAY)
    assert hc.view_mask(gray) is None
    assert hc.view_mask(np.full((100, 100), 10, np.uint8)) is None  # all dark: no view either


def test_view_mask_flag_parses():
    assert hc.build_parser().parse_args([]).view_mask is True
    assert hc.build_parser().parse_args(["--no-view-mask"]).view_mask is False


# --------------------------------------------------------------- fluor mode

def test_fluor_mode_counts_orange_glow_only():
    img = np.zeros((200, 300, 3), np.uint8)
    for x in (50, 150, 250):
        cv2.circle(img, (x, 60), 10, (0, 128, 255), -1)   # orange (H~15): counted
    cv2.circle(img, (60, 150), 10, (80, 40, 255), -1)      # red-magenta (H~170): counted
    cv2.circle(img, (160, 150), 10, (0, 255, 0), -1)       # green: ignored
    cv2.circle(img, (250, 150), 10, (40, 60, 70), -1)      # dim brown (V < 120): ignored
    particles, _ = hc.detect(img, mode="fluor")
    assert len(particles) == 4


# --------------------------------------------------------------- baseline and efficiency

@pytest.mark.parametrize("raw, baseline, expected", [
    (10, 3, 7), (10, 0, 10), (10, None, 10), (2, 5, 0), (5, 5, 0),
])
def test_baseline_subtraction(raw, baseline, expected):
    assert hc.apply_baseline(raw, baseline) == expected


@pytest.mark.parametrize("inlet, outlet, expected", [
    (100, 25, 75.0),
    (40, 0, 100.0),
    (40, 40, 0.0),
    (3, 1, 66.67),
    (10, 15, -50.0),   # outlet dirtier than inlet -> negative, reported honestly
    (0, 5, None),
    (0, 0, None),
    (None, 5, None),
    (10, None, None),
    (None, None, None),
])
def test_efficiency(inlet, outlet, expected):
    assert hc.efficiency(inlet, outlet) == expected


# --------------------------------------------------------------- CSV logging

EXPECTED_HEADER = [
    "timestamp", "event", "mode", "raw_count", "baseline", "count", "fragments", "fibres",
    "inlet", "outlet", "removal_efficiency_pct", "esp32_status", "image_file",
]


def test_csv_header_written_once(tmp_path):
    log = tmp_path / "sub" / "log.csv"
    hc.log_event(log, {"timestamp": "t1", "event": "live", "count": 3, "inlet": None})
    hc.log_event(log, {"timestamp": "t2", "event": "outlet", "count": 1, "removal_efficiency_pct": 66.67})
    with log.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == EXPECTED_HEADER
    assert hc.CSV_COLUMNS == EXPECTED_HEADER
    assert len(rows) == 3
    assert rows[1][EXPECTED_HEADER.index("inlet")] == ""  # None is written as empty
    assert rows[2][EXPECTED_HEADER.index("removal_efficiency_pct")] == "66.67"


# --------------------------------------------------------------- ESP32 (never crashes)

def test_esp32_url_normalisation():
    assert hc.esp32_url("192.168.4.1", 5) == "http://192.168.4.1/count?n=5"
    assert hc.esp32_url("http://esp.local:8080/", 0) == "http://esp.local:8080/count?n=0"


def test_send_count_never_raises_on_unreachable_host():
    status = hc.send_count("127.0.0.1:9", 3, timeout=0.5)  # port 9 (discard) is closed
    assert status.startswith("error")


# --------------------------------------------------------------- headless and batch end-to-end

def test_headless_json_and_annotated_file(tmp_path):
    src = DEMO_DIR / "synthetic_3_mixed.png"
    make_all(DEMO_DIR)
    args = hc.build_parser().parse_args(
        ["--source", str(src), "--headless", "--um-per-px", "2", "--log", str(tmp_path / "log.csv")])
    result = hc.run_headless(args, out_dir=tmp_path)
    json.dumps(result)  # must be JSON-serialisable
    exp = EXPECTED["synthetic_3_mixed.png"]
    assert (result["fragments"], result["fibres"]) == (exp["fragments"], exp["fibres"])
    assert (tmp_path / "synthetic_3_mixed_annotated.png").exists()
    assert all("length_um" in p for p in result["particles"])


def test_batch_writes_csv(tmp_path):
    make_all(DEMO_DIR)
    args = hc.build_parser().parse_args(["--batch", str(DEMO_DIR)])
    csv_path = hc.run_batch(args, out_dir=tmp_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = {r["image"].replace("\\", "/").split("/")[-1]: r for r in csv.DictReader(f)}
    for name, exp in EXPECTED.items():
        assert int(rows[name]["fragments"]) == exp["fragments"]
        assert int(rows[name]["fibres"]) == exp["fibres"]
