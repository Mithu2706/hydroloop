"""Tests for vision/compare_own.py (synthetic 'own photos' with known hand counts)."""
import csv
import json
import shutil

import cv2
import numpy as np
import pytest

import compare_own as co
import results_summary as rs
from test_tune import _photo
from yolo_detect import find_model

COUNTS = [(3, 2), (4, 1), (2, 0)]  # (fragments, curved fibres) per photo


@pytest.fixture
def own(tmp_path):
    d = tmp_path / "own"
    d.mkdir()
    rows = [{"filename": "EXAMPLE_sample01.jpg", "total": 12, "fibres": 4, "fragments": 8, "notes": "EXAMPLE ROW"}]
    for i, (frag, fib) in enumerate(COUNTS):
        cv2.imwrite(str(d / f"sample{i:02d}.jpg"), _photo(i, frag, fib))
        rows.append({"filename": f"sample{i:02d}.jpg", "total": frag + fib, "fibres": fib, "fragments": frag, "notes": ""})
    with (d / "ground_truth.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d


def _params(path, tuned_on, shape="skeleton"):
    path.write_text(json.dumps({"params": {"fibre_shape": shape}, "tuned_on": tuned_on}))
    return path


def test_compare_own_without_yolo(own, tmp_path):
    cap = tmp_path / "captures"
    params = _params(tmp_path / "best.json", "data/demo (10 images, dataset images - not held-out)")
    assert co.main(["--images", str(own), "--no-yolo", "--params", str(params), "--captures", str(cap)]) == 0

    rows = list(csv.DictReader((cap / "own_comparison.csv").open()))
    assert [r["image"] for r in rows] == ["sample00.jpg", "sample01.jpg", "sample02.jpg"]
    assert rs.methods_in(rows) == ["OpenCV", "Tuned"]
    r0 = rows[0]
    assert (r0["total"], r0["fibres"]) == ("5", "2")
    assert r0["Tuned_count"] == "5" and r0["Tuned_fibres"] == "2" and r0["Tuned_agreement_pct"] == "100.0"
    assert r0["OpenCV_fibres"] == "0"                      # v0 misses curved fibres
    assert r0["OpenCV_fibres_found"] == "0" and r0["Tuned_fibres_found"] == "2"

    meta = json.loads((cap / "own_comparison.json").read_text())
    assert meta["methods"]["Tuned_in_sample"] is False and "v0" in meta["methods"]["OpenCV"]
    for i in range(3):
        assert (cap / "own" / "opencv" / f"sample{i:02d}.png").exists()
        assert (cap / "own" / "tuned" / f"sample{i:02d}.png").exists()
        side = cv2.imread(str(cap / "video" / f"own_sample{i:02d}.png"))
        assert side.shape == (1080, 1920, 3)

    md = (cap / "RESULTS_SUMMARY.md").read_text()
    assert "Held-out: our own samples" in md and "| Tuned | Held-out: our own samples |" in md
    assert "in-sample" not in md.split("## Held-out")[1].split("## Limitations")[0]


def test_tuned_on_own_photos_is_labelled_in_sample(own, tmp_path):
    cap = tmp_path / "captures"
    params = _params(tmp_path / "best.json", "data/own (3 images, own photos)")
    assert co.main(["--images", str(own), "--no-yolo", "--params", str(params), "--captures", str(cap)]) == 0
    md = (cap / "RESULTS_SUMMARY.md").read_text()
    assert rs.TUNED_OWN_INSAMPLE_LABEL in md and "its numbers are in-sample" in md


def test_no_tuned_and_missing_params(own, tmp_path):
    cap = tmp_path / "captures"
    assert co.main(["--images", str(own), "--no-yolo", "--no-tuned", "--no-summary", "--captures", str(cap)]) == 0
    assert rs.methods_in(list(csv.DictReader((cap / "own_comparison.csv").open()))) == ["OpenCV"]
    assert not (cap / "RESULTS_SUMMARY.md").exists()
    assert co.main(["--images", str(own), "--no-yolo", "--params", str(tmp_path / "none.json"),
                    "--captures", str(cap)]) == 1


def test_only_example_row_means_no_photos(tmp_path, capsys):
    d = tmp_path / "own"
    d.mkdir()
    shutil.copy(co.OWN_DIR / "ground_truth.csv", d / "ground_truth.csv")  # the repo template: EXAMPLE row only
    assert co.main(["--images", str(d), "--no-yolo", "--captures", str(tmp_path / "c")]) == 1
    assert "no photos to compare yet" in capsys.readouterr().err


def test_side_by_side_layout():
    a = np.full((300, 400, 3), 200, np.uint8)
    b = np.full((500, 200), 100, np.uint8)
    out = co.side_by_side("title", [("A", a), ("B", b), ("C", a)], width=960)
    assert out.shape == (540, 960, 3)


@pytest.mark.skipif(find_model() is None, reason="no YOLO model in models/")
def test_compare_own_with_yolo(own, tmp_path):
    cap = tmp_path / "captures"
    assert co.main(["--images", str(own), "--no-tuned", "--captures", str(cap)]) == 0
    rows = list(csv.DictReader((cap / "own_comparison.csv").open()))
    assert rs.methods_in(rows) == ["OpenCV", "YOLO"]
    assert (cap / "own" / "yolo" / "sample00.png").exists()
    assert "models/best" in json.loads((cap / "own_comparison.json").read_text())["methods"]["YOLO"]
