"""Tests for the dataset helpers: pick_demo_images.py and compare.py (no download needed)."""
import csv

import compare
import pick_demo_images as pdi


# --------------------------------------------------------------- pick_demo_images

def test_class_kinds_maps_by_prefix(tmp_path):
    y = tmp_path / "data.yaml"
    y.write_text("names: ['fiber', 'film', 'fragment', 'pallet', 'other']\nnc: 5\n", encoding="utf-8")
    assert pdi.class_kinds(y) == {0: "fibre", 1: "film", 2: "fragment", 3: "bead", 4: "other"}


def test_count_labels(tmp_path):
    lf = tmp_path / "a.txt"
    lf.write_text("0 .5 .5 .1 .1\n2 .5 .5 .1 .1\n2 .1 .1 .1 .1\n3 .2 .2 .1 .1\n\n", encoding="utf-8")
    c = pdi.count_labels(lf, {0: "fibre", 1: "film", 2: "fragment", 3: "bead"})
    assert (c["total"], c["fibre"], c["fragment"], c["bead"], c["film"]) == (4, 1, 2, 1, 0)


def test_source_key_groups_augmented_copies(tmp_path):
    a = tmp_path / "12-b_png_jpg.rf.aaa.jpg"
    b = tmp_path / "12-b_png_jpg.rf.bbb.jpg"
    assert pdi.source_key(a) == pdi.source_key(b) == "12-b_png_jpg"


def test_pick_keeps_one_per_original(tmp_path):
    pool = [{"path": tmp_path / n} for n in
            ("1_jpg.rf.a.jpg", "1_jpg.rf.b.jpg", "2_jpg.rf.a.jpg", "3_jpg.rf.a.jpg")]
    names = [r["path"].name for r in pdi.pick(pool, 3)]
    assert names == ["1_jpg.rf.a.jpg", "2_jpg.rf.a.jpg", "3_jpg.rf.a.jpg"]


# --------------------------------------------------------------- compare

def test_agreement():
    assert compare.agreement(10, 10) == 100.0
    assert compare.agreement(10, 12) == 80.0
    assert compare.agreement(10, 7) == 70.0
    assert compare.agreement(10, 25) == 0.0  # off by more than 100% clamps to 0
    assert compare.agreement(0, 0) == 100.0
    assert compare.agreement(0, 3) == 0.0


def test_compare_joins_on_file_name_and_summarises():
    batch = [
        {"image": r"C:\x\data\demo\a.jpg", "count": "12", "fragments": "10", "fibres": "2"},
        {"image": "data/demo/b.jpg", "count": "5", "fragments": "5", "fibres": "0"},
        {"image": "data/demo/not_in_truth.jpg", "count": "1", "fragments": "1", "fibres": "0"},
    ]
    truth = [
        {"filename": "a.jpg", "total_labels": "10", "fibre_labels": "3", "fragment_labels": "4"},
        {"filename": "b.jpg", "total_labels": "5", "fibre_labels": "1", "fragment_labels": "2"},
    ]
    rows = compare.compare(batch, truth)
    assert [r["image"] for r in rows] == ["a.jpg", "b.jpg"]
    assert rows[0]["abs_error"] == 2 and rows[0]["agreement_pct"] == 80.0
    assert compare.summary(rows) == (1.0, 90.0)


def test_compare_main_writes_csv(tmp_path):
    b, t, out = tmp_path / "batch.csv", tmp_path / "truth.csv", tmp_path / "cmp.csv"
    with b.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "mode", "count", "fragments", "fibres", "annotated_file"])
        w.writerow(["a.jpg", "bright", "9", "8", "1", "x.png"])
    with t.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(pdi.GT_COLUMNS)
        w.writerow(["a.jpg", "10", "2", "3", "4", "1"])
    assert compare.main(["--batch", str(b), "--truth", str(t), "--out", str(out)]) == 0
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == compare.COLUMNS
    assert rows[0]["abs_error"] == "1"
