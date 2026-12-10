"""Tests for vision/tune.py (small synthetic images, no dataset needed)."""
import csv
import json

import cv2
import numpy as np
import pytest

import hydroloop_counter as hc
import tune

TINY_GRID = {"block": [31], "c": [10], "open_px": [3], "close_px": [3], "min_area": [15, 200],
             "fibre_shape": ["rect", "skeleton"], "fibre_aspect": [4.0]}


def _photo(seed: int, n_frag: int, n_curved: int) -> np.ndarray:
    """Fragments (discs, ~300 px) and curved fibres on a light background, in a grid so nothing touches."""
    rng = np.random.default_rng(seed)
    img = np.clip(235 + rng.normal(0, 3, (300, 600)), 0, 255).astype(np.uint8)
    cells = [(60 + 120 * (i % 5), 70 + 150 * (i // 5)) for i in range(10)]
    for k in range(n_frag):
        cv2.circle(img, cells[k], 10, 40, -1)
    for k in range(n_curved):
        cv2.ellipse(img, cells[n_frag + k], (40, 40), 0, 30, 300, 40, 3)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def photos(tmp_path):
    """4 photos with hand counts; the counts include curved fibres, which only 'skeleton' gets right."""
    rows = []
    for i, (frag, curved) in enumerate([(3, 2), (4, 1), (2, 3), (5, 2)]):
        name = f"p{i}.png"
        cv2.imwrite(str(tmp_path / name), _photo(i, frag, curved))
        rows.append({"filename": name, "total": frag + curved, "fibres": curved, "fragments": frag, "notes": ""})
    rows.append({"filename": "EXAMPLE_sample01.jpg", "total": 12, "fibres": 4, "fragments": 8, "notes": "x"})
    rows.append({"filename": "missing.jpg", "total": 1, "fibres": 0, "fragments": 1, "notes": ""})
    with (tmp_path / "ground_truth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def test_read_truth_skips_example_and_missing(photos, capsys):
    truth = tune.read_truth(photos / "ground_truth.csv", photos)
    assert [t["file"].name for t in truth] == ["p0.png", "p1.png", "p2.png", "p3.png"]
    assert truth[0]["total"] == 5 and truth[0]["fibres"] == 2
    assert "missing.jpg" in capsys.readouterr().err


def test_read_truth_accepts_dataset_columns(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), _photo(0, 1, 0))
    (tmp_path / "gt.csv").write_text("filename,total_labels,fibre_labels\na.png,3,1\n")
    assert tune.read_truth(tmp_path / "gt.csv", tmp_path)[0] == {"file": tmp_path / "a.png", "total": 3, "fibres": 1}
    (tmp_path / "bad.csv").write_text("filename,count\na.png,3\n")
    with pytest.raises(ValueError):
        tune.read_truth(tmp_path / "bad.csv", tmp_path)


def test_defaults_come_first_in_grid():
    g = tune.with_defaults_first({"block": [21, 31, 41], "min_area": [50, 15], "c": [3, 4]})
    assert g == {"block": [31, 21, 41], "min_area": [15, 50], "c": [3, 4]}


def test_tune_finds_skeleton_for_curved_fibres(photos):
    r = tune.tune(tune.read_truth(photos / "ground_truth.csv", photos), TINY_GRID)
    assert r["configs_tried"] == 4
    assert r["params"]["fibre_shape"] == "skeleton" and r["params"]["min_area"] == 15
    assert r["in_sample"]["fibre_count_agreement_pct"] == 100.0
    assert r["v0_defaults"]["fibre_count_agreement_pct"] < 100.0
    assert r["in_sample"]["score"] >= r["v0_defaults"]["score"]
    assert r["per_image"][0] == {"image": "p0.png", "true": 5, "true_fibres": 2, "count": 5, "fibres": 2}
    hc.params_from_dict(r["params"])  # loadable


def test_leave_one_out_is_not_in_sample():
    """Config 0 wins in-sample (mean 63.3), but each image scored by settings picked without it does worse."""
    score = np.array([[10.0, 90, 90], [95.0, 40, 40]])
    s = {"score": score, "count": score, "fibre": score, "abs_err": np.zeros_like(score)}
    assert tune.best_config(score) == 0
    # leave image 0 out -> config 0 -> scores 10; leave 1 or 2 out -> config 1 -> scores 40
    assert tune.leave_one_out(s)["score"] == pytest.approx((10 + 40 + 40) / 3, abs=0.1)
    assert tune.summary(s, 0)["score"] == pytest.approx(63.3, abs=0.1)


def test_main_writes_relative_json(photos, tmp_path):
    out = tmp_path / "best.json"
    assert tune.main(["--images", str(photos), "--quick", "--out", str(out)]) == 0
    d = json.loads(out.read_text())
    assert set(d) >= {"params", "tuned_on", "score_in_sample", "score_leave_one_out", "v0_defaults_score", "note"}
    assert "not held-out" in d["tuned_on"] and "optimistic" in d["note"]
    assert hc.load_params(out).fibre_shape in hc.FIBRE_SHAPES


def test_main_errors(tmp_path, photos):
    assert tune.main(["--images", str(tmp_path / "none")]) == 1
    assert tune.main(["--images", str(photos), "--weight", "2"]) == 2
    one = tmp_path / "one"
    one.mkdir()
    cv2.imwrite(str(one / "a.png"), _photo(0, 1, 0))
    (one / "ground_truth.csv").write_text("filename,total,fibres\na.png,1,0\n")
    assert tune.main(["--images", str(one)]) == 1


def test_repo_best_params_loads():
    p = hc.load_params(tune.OUT)
    assert p.fibre_shape in hc.FIBRE_SHAPES
    d = json.loads(tune.OUT.read_text())
    assert "/Users/" not in json.dumps(d) and "C:\\\\" not in json.dumps(d)
