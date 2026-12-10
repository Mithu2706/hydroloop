"""Tests for yolo_detect.py and compare_methods.py.

Tests that need the trained model skip cleanly when models/best.pt (or ultralytics) is missing.
Everything else runs with fake detections.
"""
import csv
import importlib.util
import json

import cv2
import numpy as np
import pytest

import compare_methods as cm
import yolo_detect as yd

MODEL = yd.find_model()
HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None
needs_model = pytest.mark.skipif(
    MODEL is None or MODEL.suffix != ".pt" or not HAS_ULTRALYTICS,
    reason="models/best.pt or ultralytics missing (train with notebooks/train_yolov8_colab.ipynb)")
needs_onnx = pytest.mark.skipif(
    not (yd.MODELS_DIR / "best.onnx").exists() or not HAS_ULTRALYTICS,
    reason="models/best.onnx or ultralytics missing")


# --------------------------------------------------------------- pure functions (always run)

@pytest.mark.parametrize("name, kind", [
    ("fiber", "fibre"), ("Fiber", "fibre"), ("fibre", "fibre"), ("Fragment", "fragment"),
    ("film", "film"), ("pallet", "bead"), ("Beads", "bead"), ("pellet", "bead"), ("Microplastic", "other"),
])
def test_kind_for(name, kind):
    assert yd.kind_for(name) == kind


def test_summarize_counts_and_confidence():
    names = {0: "fiber", 1: "film", 2: "fragment", 3: "pallet"}
    r = yd.summarize([0, 0, 2, 3], [0.9, 0.7, 0.5, 0.8], names, boxes=[[0, 0, 10, 10]] * 4)
    assert r["total"] == 4
    assert r["counts"] == {"fiber": 2, "film": 0, "fragment": 1, "pallet": 1}
    assert r["mean_confidence"] == {"fiber": 0.8, "fragment": 0.5, "pallet": 0.8}
    assert r["kinds"]["fibre"] == 2 and r["kinds"]["bead"] == 1 and r["kinds"]["film"] == 0
    assert r["detections"][0] == {"class": "fiber", "kind": "fibre", "confidence": 0.9, "box": [0, 0, 10, 10]}
    json.dumps(r)


def test_summarize_empty_and_list_names():
    r = yd.summarize([], [], ["Beads", "Fiber", "Fragment"])
    assert r["total"] == 0
    assert r["counts"] == {"Beads": 0, "Fiber": 0, "Fragment": 0}
    assert r["mean_confidence"] == {}


def test_find_model(tmp_path):
    assert yd.find_model(tmp_path / "nope.pt") is None
    f = tmp_path / "best.pt"
    f.write_bytes(b"x")
    assert yd.find_model(f) == f


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_yolov8_colab"):
        yd.YoloDetector(tmp_path / "missing.pt")
    assert yd.main(["--source", str(tmp_path), "--model", str(tmp_path / "missing.pt")]) == 1


def test_list_images(tmp_path):
    for n in ("b.jpg", "a.png", "notes.txt"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in yd.list_images(tmp_path)] == ["a.png", "b.jpg"]
    with pytest.raises(FileNotFoundError):
        yd.list_images(tmp_path / "missing")


# --------------------------------------------------------------- compare_methods (always run, fake detectors)

def test_load_label_boxes_and_matching(tmp_path):
    lf = tmp_path / "x.txt"
    lf.write_text("0 0.25 0.5 0.1 0.2\n2 0.75 0.5 0.1 0.1\n", encoding="utf-8")
    boxes = cm.load_label_boxes(lf, {0: "fibre", 2: "fragment"}, 200, 100)
    assert boxes[0] == ("fibre", pytest.approx((40.0, 40.0, 60.0, 60.0)))
    assert boxes[1][0] == "fragment"
    assert cm.centre_inside((45, 45, 55, 55), boxes[0][1])
    assert not cm.centre_inside((100, 45, 110, 55), boxes[0][1])
    dets = [("fragment", (45, 45, 55, 55)), ("fibre", (140, 40, 160, 60))]
    assert cm.fibre_matches(boxes, dets) == (1, 0, 1)  # found, but classed as fragment
    assert cm.fibre_matches(boxes, [("fibre", (48, 48, 52, 52))]) == (1, 1, 1)


@pytest.fixture
def mini_dataset(tmp_path):
    """Two images with label files, a data.yaml and a ground_truth.csv."""
    root = tmp_path / "ds"
    (root / "test" / "labels").mkdir(parents=True)
    (root / "data.yaml").write_text("names: ['fiber', 'film', 'fragment', 'pallet']\nnc: 4\n", encoding="utf-8")
    demo = tmp_path / "demo"
    demo.mkdir()
    labels = {"a.jpg": "0 0.5 0.5 0.2 0.2\n2 0.2 0.2 0.1 0.1\n", "b.jpg": "2 0.5 0.5 0.1 0.1\n"}
    for name, text in labels.items():
        cv2.imwrite(str(demo / name), np.full((100, 100, 3), 220, np.uint8))
        (root / "test" / "labels" / name.replace(".jpg", ".txt")).write_text(text, encoding="utf-8")
    truth = [{"filename": "a.jpg", "total_labels": "2"}, {"filename": "b.jpg", "total_labels": "1"}]
    return root, demo, truth


def test_compare_images_with_fake_methods(mini_dataset, tmp_path):
    root, demo, truth = mini_dataset
    good = lambda img: {"total": 2, "boxes": [("fibre", (48, 48, 52, 52)), ("fragment", (18, 18, 22, 22))]}  # noqa: E731
    bad = lambda img: {"total": 4, "boxes": [("fragment", (48, 48, 52, 52))]}  # noqa: E731
    rows = cm.compare_images(truth, demo, root, {"OpenCV": bad, "YOLO": good})
    a, b = rows
    assert a["labels"] == 2 and a["true_fibres"] == 1 and b["true_fibres"] == 0
    assert (a["YOLO_count"], a["YOLO_agreement_pct"], a["YOLO_fibres_found"]) == (2, 100.0, 1)
    assert (a["OpenCV_count"], a["OpenCV_agreement_pct"], a["OpenCV_fibres_found"]) == (4, 0.0, 0)
    assert a["OpenCV_fibres_found_any"] == 1

    s = cm.summarize(rows, ["OpenCV", "YOLO"])
    assert s["YOLO"]["fibre_recall_pct"] == 100.0 and s["OpenCV"]["fibre_recall_pct"] == 0.0
    assert s["OpenCV"]["fibre_found_any_pct"] == 100.0

    out = tmp_path / "cmp.csv"
    cm.write_csv(rows, out)
    with out.open(newline="") as f:
        header = next(csv.reader(f))
    assert header[:2] == ["image", "labels"] and "YOLO_agreement_pct" in header
    chart = cm.plot(rows, ["OpenCV", "YOLO"], s, tmp_path / "video" / "chart.png")
    img = cv2.imread(str(chart))
    assert img is not None and img.shape[1] == 1920


def test_opencv_method_returns_boxes():
    img = np.full((200, 200, 3), 235, np.uint8)
    cv2.circle(img, (60, 60), 8, (40, 40, 40), -1)
    cv2.line(img, (100, 150), (170, 150), (40, 40, 40), 5)
    res = cm.opencv_method(img)
    assert res["total"] == 2
    assert sorted(k for k, _ in res["boxes"]) == ["fibre", "fragment"]


def test_compare_methods_cli_reports_missing_model(tmp_path):
    assert cm.main(["--model", str(tmp_path / "missing.pt")]) == 1


# --------------------------------------------------------------- real model (skip without best.pt)

@pytest.fixture(scope="module")
def detector():
    return yd.YoloDetector(MODEL)


@needs_model
def test_detector_on_synthetic_frame(detector):
    img = np.full((640, 640, 3), 200, np.uint8)
    result, annotated = detector.detect(img)
    assert annotated.shape == img.shape
    assert result["total"] == len(result["detections"]) == sum(result["counts"].values())
    assert set(result["counts"]) == set(detector.names.values())
    assert all(0 <= d["confidence"] <= 1 for d in result["detections"])


@needs_model
def test_cli_writes_annotated_images_and_csv(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    cv2.imwrite(str(src / "frame.png"), np.full((320, 320, 3), 210, np.uint8))
    out = tmp_path / "out"
    assert yd.main(["--source", str(src), "--model", str(MODEL), "--out", str(out)]) == 0
    assert (out / "frame_yolo.png").exists()
    with (out / "yolo_results.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1 and int(rows[0]["total"]) >= 0


@needs_onnx
def test_onnx_model_runs():
    onnx = yd.YoloDetector(yd.MODELS_DIR / "best.onnx")
    result, _ = onnx.detect(np.full((640, 640, 3), 200, np.uint8))
    assert onnx.names and set(result["counts"]) == set(onnx.names.values())
