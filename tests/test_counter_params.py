"""Tests for the counter's settings (Params, --params) and the curved-fibre (skeleton) measure."""
import json
import math

import cv2
import numpy as np
import pytest

import hydroloop_counter as hc
from make_synthetic import EXPECTED, make_all

SKEL = hc.Params(fibre_shape="skeleton")


def canvas(n=240):
    return np.full((n, n), 235, np.uint8)


def kinds(image, params):
    return [p["kind"] for p in hc.detect(image, params=params)[0]]


# --------------------------------------------------------------------------- settings

def test_defaults_are_the_v0_settings():
    p = hc.DEFAULT_PARAMS
    assert (p.block, p.c, p.open_px, p.close_px, p.min_area, p.max_area) == (31, 10, 3, 3, 15, 50000)
    assert p.fibre_aspect == hc.FIBRE_ASPECT == 4.0 and p.fibre_shape == "rect"


@pytest.mark.parametrize("bad", [dict(block=30), dict(block=1), dict(open_px=0), dict(min_area=100, max_area=10),
                                 dict(fibre_aspect=1), dict(fibre_shape="blob"), dict(fibre_uniform=1.5)])
def test_invalid_params_rejected(bad):
    with pytest.raises(ValueError):
        hc.Params(**bad)


def test_params_from_dict_and_file(tmp_path):
    assert hc.params_from_dict({"block": 41, "fibre_shape": "skeleton"}) == hc.Params(block=41, fibre_shape="skeleton")
    wrapped = {"params": {"c": 6, "min_area": 30}, "tuned_on": "x", "score": 1}
    assert hc.params_from_dict(wrapped) == hc.Params(c=6, min_area=30)
    with pytest.raises(ValueError, match="unknown"):
        hc.params_from_dict({"blok": 3})
    f = tmp_path / "p.json"
    f.write_text(json.dumps(wrapped))
    assert hc.load_params(f).c == 6
    with pytest.raises(FileNotFoundError):
        hc.load_params(tmp_path / "missing.json")
    assert hc.params_from_dict(hc.params_dict(hc.Params(block=51))) == hc.Params(block=51)


def test_cli_precedence(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"params": {"min_area": 40, "fibre_shape": "skeleton"}}))
    parse = hc.build_parser().parse_args
    assert hc.resolve_params(parse([])) == hc.DEFAULT_PARAMS
    p = hc.resolve_params(parse(["--params", str(f)]))
    assert p.min_area == 40 and p.fibre_shape == "skeleton"
    p = hc.resolve_params(parse(["--params", str(f), "--min-area", "5", "--fibre-shape", "rect"]))
    assert p.min_area == 5 and p.fibre_shape == "rect"


def test_cli_errors(tmp_path, capsys):
    assert hc.main(["--headless", "--source", "x.png", "--min-area", "500", "--max-area", "100"]) == 2
    assert "--min-area is larger than --max-area" in capsys.readouterr().err
    assert hc.main(["--headless", "--source", "x.png", "--params", str(tmp_path / "none.json")]) == 1
    bad = tmp_path / "bad.json"
    bad.write_text('{"block": 4}')
    assert hc.main(["--headless", "--source", "x.png", "--params", str(bad)]) == 2


def test_params_change_detection():
    img = canvas()
    cv2.circle(img, (60, 60), 3, 40, -1)    # ~28 px
    cv2.circle(img, (160, 160), 12, 40, -1)  # ~450 px
    assert len(hc.detect(img)[0]) == 2
    assert len(hc.detect(img, params=hc.Params(min_area=100))[0]) == 1
    assert len(hc.detect(img, params=hc.Params(min_area=100), min_area=5)[0]) == 2  # argument wins


# --------------------------------------------------------------------------- skeleton geometry

def test_thin_gives_one_pixel_line():
    bar = np.zeros((30, 80), np.uint8)
    bar[10:19, 10:70] = 1
    skel = hc.thin(bar)
    assert skel.sum() > 0 and skel.sum(axis=0).max() == 1  # one pixel per column
    assert set(np.unique(skel)) <= {0, 1}


def test_skeleton_length_counts_diagonals():
    line = np.zeros((20, 20), np.uint8)
    line[5, 2:12] = 1
    assert hc.skeleton_length(line) == pytest.approx(9.0)
    diag = np.eye(10, dtype=np.uint8)
    assert hc.skeleton_length(diag) == pytest.approx(9 * math.sqrt(2))
    assert hc.skeleton_length(np.zeros((5, 5), np.uint8)) == 0.0


def test_skeleton_shape_of_bar_and_disc():
    bar = np.zeros((40, 80), np.uint8)
    bar[15:25, 10:50] = 1  # 40 x 10
    length, width = hc.skeleton_shape(bar)
    assert length == pytest.approx(40, abs=4) and width == pytest.approx(10, abs=2)
    disc = np.zeros((60, 60), np.uint8)
    cv2.circle(disc, (30, 30), 20, 1, -1)
    length, width = hc.skeleton_shape(disc)
    assert length / width < 1.5
    assert hc.skeleton_shape(np.zeros((5, 5), np.uint8)) == (0.0, 0.0)


# --------------------------------------------------------------------------- fibre vs fragment

def _c_fibre():
    im = canvas()
    cv2.ellipse(im, (120, 120), (60, 60), 0, 20, 340, 40, 4)
    return im


def _s_fibre():
    im = canvas()
    cv2.ellipse(im, (90, 120), (30, 30), 0, 0, 180, 40, 3)
    cv2.ellipse(im, (150, 120), (30, 30), 0, 180, 360, 40, 3)
    return im


@pytest.mark.parametrize("make", [_c_fibre, _s_fibre])
def test_curved_fibres_only_caught_by_skeleton(make):
    im = make()
    assert kinds(im, hc.DEFAULT_PARAMS) == ["fragment"]  # v0 misses curved fibres
    ps, _ = hc.detect(im, params=SKEL)
    assert [p["kind"] for p in ps] == ["fibre"] and ps[0]["shape"] == "skeleton"
    assert ps[0]["long_px"] > 150  # length along the curve, not the bounding box


def _disc():
    im = canvas()
    cv2.circle(im, (120, 120), 20, 40, -1)
    return im


def _crescent():
    im = canvas()
    cv2.circle(im, (120, 120), 50, 40, -1)
    cv2.circle(im, (150, 120), 40, 235, -1)
    return im


def _slit_disc():
    im = canvas()
    cv2.circle(im, (120, 120), 60, 40, -1)
    cv2.line(im, (120, 120), (120, 50), 235, 3)
    return im


def _wedge():
    rng = np.random.default_rng(3)
    pts = (np.array([[120, 120]]) + rng.normal(0, 18, (12, 2))).astype(np.int32)
    im = canvas()
    cv2.fillPoly(im, [cv2.convexHull(pts)], 40)
    return im


@pytest.mark.parametrize("make", [_disc, _crescent, _slit_disc, _wedge])
def test_fragments_stay_fragments_with_skeleton(make):
    assert kinds(make(), SKEL) == ["fragment"]


def test_straight_fibre_is_a_fibre_either_way():
    im = canvas()
    cv2.rectangle(im, (50, 115), (170, 125), 40, -1)
    assert kinds(im, hc.DEFAULT_PARAMS) == kinds(im, SKEL) == ["fibre"]


def test_broken_rim_guard():
    """A C-shaped outline is a fibre over background but a fragment's rim over a dark particle."""
    rim = np.zeros((240, 240), np.uint8)
    cv2.ellipse(rim, (120, 120), (57, 57), 0, 30, 330, 255, 6)
    c = max(cv2.findContours(rim, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    solid = canvas()
    cv2.circle(solid, (120, 120), 60, 40, -1)
    fibre = canvas()
    fibre[rim > 0] = 40
    assert hc.encloses_particle(solid, c) and not hc.encloses_particle(fibre, c)
    assert hc.classify(c, SKEL, solid)["kind"] == "fragment"
    assert hc.classify(c, SKEL, fibre)["kind"] == "fibre"
    assert hc.classify(c, hc.DEFAULT_PARAMS, solid)["shape"] == "rect"


def test_synthetic_counts_unchanged_with_skeleton(tmp_path):
    paths = make_all(tmp_path)
    for name, exp in EXPECTED.items():
        ps, _ = hc.detect(hc.read_image(paths[name]), params=SKEL)
        assert hc.split_counts(ps) == (exp["fragments"], exp["fibres"]), name


def test_headless_with_skeleton_flag(tmp_path):
    img = tmp_path / "c.png"
    cv2.imwrite(str(img), _c_fibre())
    args = hc.build_parser().parse_args(["--headless", "--source", str(img), "--fibre-shape", "skeleton",
                                         "--log", str(tmp_path / "log.csv")])
    r = hc.run_headless(args, out_dir=tmp_path)
    assert (r["fibres"], r["fragments"]) == (1, 0)


def test_compare_methods_opencv_uses_params():
    import compare_methods as cm
    im = cv2.cvtColor(_c_fibre(), cv2.COLOR_GRAY2BGR)
    assert [k for k, _ in cm.opencv_method(im)["boxes"]] == ["fragment"]
    assert [k for k, _ in cm.opencv_method(im, SKEL)["boxes"]] == ["fibre"]
