"""Tests for results_summary.py and check_leakage.py (small synthetic inputs, no dataset needed)."""
import csv
import json

import cv2
import numpy as np

import check_leakage as cl
import results_summary as rs

DEMO_ROWS = [
    {"image": "a.jpg", "labels": "10", "true_fibres": "4",
     "OpenCV_count": "12", "OpenCV_agreement_pct": "80.0", "OpenCV_fibres_found": "1", "OpenCV_fibres_found_any": "3",
     "YOLO_count": "10", "YOLO_agreement_pct": "100.0", "YOLO_fibres_found": "4", "YOLO_fibres_found_any": "4"},
    {"image": "b.jpg", "labels": "20", "true_fibres": "0",
     "OpenCV_count": "16", "OpenCV_agreement_pct": "80.0", "OpenCV_fibres_found": "0", "OpenCV_fibres_found_any": "0",
     "YOLO_count": "22", "YOLO_agreement_pct": "90.0", "YOLO_fibres_found": "0", "YOLO_fibres_found_any": "0"},
]


def test_metrics():
    s = rs.metrics(DEMO_ROWS, "OpenCV")
    assert s == {"agreement": 80.0, "mae": 3.0, "fibre_recall": 25.0, "fibre_any": 75.0, "images": 2}
    assert rs.metrics(DEMO_ROWS, "YOLO")["fibre_recall"] == 100.0


def test_table_rows_use_required_labels():
    rows = rs.table_rows(DEMO_ROWS, None)
    assert [r[0] for r in rows] == ["OpenCV", "YOLO", "OpenCV", "YOLO"]
    assert rows[0][1] == "Dataset images - NOT held-out (dataset is a few slides photographed repeatedly)"
    assert rows[2][1] == "Not possible - no independent images in this dataset"
    assert rows[2][2:] == ["-", "-", "-", "-"]
    assert rows[0][2:] == ["80.0%", "3.0", "25.0%", "75.0%"]


def test_build_markdown_without_own_photos():
    leak = {"test_images": 5, "phash64_whole": {"threshold": 8, "test_within_threshold": 5,
                                                "nearest_train_valid": {"min": 0, "median": 0.0, "max": 0},
                                                "test_vs_test": {"min": 0, "median": 2.0, "max": 6}},
            "phash256_view": {"threshold": 4, "test_within_threshold": 5,
                              "nearest_train_valid": {"min": 0, "median": 0.0, "max": 2},
                              "test_vs_test": {"min": 0, "median": 8.0, "max": 20}}}
    md, console = rs.build(DEMO_ROWS, leak, None)
    assert "5 of 5" in md and "CC BY 4.0" in md and "Pending: no photos yet" in md
    assert "| Method | Data |" in md
    assert "NOT held-out" in console


def test_main_writes_file(tmp_path):
    demo = tmp_path / "demo.csv"
    with demo.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(DEMO_ROWS[0]))
        w.writeheader()
        w.writerows(DEMO_ROWS)
    out = tmp_path / "RESULTS.md"
    assert rs.main(["--demo", str(demo), "--leak", str(tmp_path / "none.json"),
                    "--own", str(tmp_path / "none.csv"), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "Leakage check not run" in text and "80.0%" in text


def test_check_leakage_flags_copies(tmp_path):
    """A test image that is a copy of a train image is flagged; a different one is not."""
    rng = np.random.default_rng(0)
    for split in ("train", "valid", "test"):
        (tmp_path / split / "images").mkdir(parents=True)

    def scene(seed):
        r = np.random.default_rng(seed)
        img = np.zeros((256, 256, 3), np.uint8)
        cv2.circle(img, (128, 128), 120, (200, 200, 200), -1)
        for _ in range(40):
            x, y = r.integers(60, 196, 2)
            cv2.circle(img, (int(x), int(y)), int(r.integers(3, 12)), (40, 40, 40), -1)
        return img

    cv2.imwrite(str(tmp_path / "train" / "images" / "s1.png"), scene(1))
    cv2.imwrite(str(tmp_path / "valid" / "images" / "s2.png"), scene(2))
    noisy = np.clip(scene(1).astype(int) + rng.integers(-3, 4, (256, 256, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(tmp_path / "test" / "images" / "copy.png"), noisy)
    cv2.imwrite(str(tmp_path / "test" / "images" / "new.png"), scene(99))

    r = cl.check(tmp_path, max_distance=8, view_max_distance=4)
    assert r["test_images"] == 2 and r["train_valid_images"] == 2
    assert r["phash256_view"]["test_within_threshold"] == 1
    assert r["phash256_view"]["nearest_train_valid"]["min"] <= 4
    json.dumps(r)
