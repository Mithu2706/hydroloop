"""Count microplastic particles with a trained YOLOv8 model (best.pt or best.onnx).

Train the model with notebooks/train_yolov8_colab.ipynb, then copy best.pt (or best.onnx)
into models/.

    python vision/yolo_detect.py --source data/demo              # folder
    python vision/yolo_detect.py --source img.jpg --json         # one image, JSON output
    python vision/yolo_detect.py --source data/demo --model models/best.onnx --conf 0.4

Prints counts per class with mean confidence, saves annotated images to captures/yolo/
and writes captures/yolo/yolo_results.csv.

Class names from the model are also mapped to HydroLoop kinds by prefix
(fib* -> fibre, frag* -> fragment, film* -> film, bead*/pall*/pell* -> bead), so results from
different datasets can be compared with the OpenCV counter.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DEFAULT_MODELS = [MODELS_DIR / "best.pt", MODELS_DIR / "best.onnx"]
OUT_DIR = ROOT / "captures" / "yolo"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
KIND_PREFIXES = {"fib": "fibre", "frag": "fragment", "film": "film",
                 "bead": "bead", "pall": "bead", "pell": "bead"}
KINDS = ["fibre", "fragment", "bead", "film", "other"]


def project_path(path: str | Path) -> str:
    """Relative to the project when inside it (no personal folder names in saved CSVs)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def kind_for(class_name: str) -> str:
    n = class_name.lower()
    return next((k for pre, k in KIND_PREFIXES.items() if n.startswith(pre)), "other")


def find_model(path: str | Path | None = None) -> Path | None:
    """The given model path if it exists, else models/best.pt, else models/best.onnx."""
    if path:
        p = Path(path)
        return p if p.exists() else None
    return next((p for p in DEFAULT_MODELS if p.exists()), None)


def summarize(class_ids, confidences, names, boxes=None) -> dict:
    """Turn raw detections into counts. Pure function: no model needed.

    class_ids, confidences: sequences of equal length; names: {id: name} or list;
    boxes: optional xyxy boxes, one per detection.
    """
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    detections = []
    for i, (cid, conf) in enumerate(zip(class_ids, confidences)):
        name = names.get(int(cid), str(int(cid)))
        det = {"class": name, "kind": kind_for(name), "confidence": round(float(conf), 3)}
        if boxes is not None:
            det["box"] = [round(float(v), 1) for v in boxes[i]]
        detections.append(det)

    counts = Counter(d["class"] for d in detections)
    confs = defaultdict(list)
    for d in detections:
        confs[d["class"]].append(d["confidence"])
    kinds = Counter(d["kind"] for d in detections)
    return {
        "total": len(detections),
        "counts": {name: counts.get(name, 0) for name in names.values()},
        "mean_confidence": {c: round(sum(v) / len(v), 3) for c, v in confs.items()},
        "kinds": {k: kinds.get(k, 0) for k in KINDS},
        "detections": detections,
    }


class YoloDetector:
    """Thin wrapper around an Ultralytics YOLO model."""

    def __init__(self, model_path: str | Path | None = None, conf: float = 0.25, imgsz: int = 640):
        path = find_model(model_path)
        if path is None:
            wanted = model_path or " or ".join(str(p) for p in DEFAULT_MODELS)
            raise FileNotFoundError(
                f"YOLO model not found: {wanted}\n"
                "Train it with notebooks/train_yolov8_colab.ipynb and copy best.pt into models/.")
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError("ultralytics is not installed: pip install ultralytics onnxruntime") from e
        self.path = path
        self.conf = conf
        self.imgsz = imgsz
        self.model = YOLO(str(path), task="detect")

    @property
    def names(self) -> dict:
        return dict(self.model.names)

    def detect(self, image: np.ndarray | str | Path) -> tuple[dict, np.ndarray]:
        """Detect on a BGR image (or image path). Returns (summary, annotated BGR image)."""
        src = str(image) if isinstance(image, (str, Path)) else image
        r = self.model.predict(src, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        b = r.boxes
        result = summarize(b.cls.tolist(), b.conf.tolist(), r.names, b.xyxy.tolist())
        return result, r.plot()


def list_images(source: str | Path) -> list[Path]:
    src = Path(source)
    if src.is_dir():
        return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if src.is_file():
        return [src]
    raise FileNotFoundError(f"--source not found: {src}")


def run(args) -> list[dict]:
    import cv2

    detector = YoloDetector(args.model, conf=args.conf, imgsz=args.imgsz)
    images = list_images(args.source)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(detector.names.values())
    results = []
    for img_path in images:
        data = np.fromfile(str(img_path), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            print(f"skip (unreadable): {img_path}", file=sys.stderr)
            continue
        result, annotated = detector.detect(image)
        out_file = out_dir / f"{img_path.stem}_yolo.png"
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            buf.tofile(str(out_file))
        results.append({"image": str(img_path), "annotated_file": project_path(out_file), **result})
        if not args.json:
            parts = ", ".join(f"{n} {result['counts'][n]}"
                              + (f" (conf {result['mean_confidence'][n]:.2f})" if n in result["mean_confidence"] else "")
                              for n in names)
            print(f"{img_path.name}: {result['total']} | {parts}")

    csv_path = out_dir / "yolo_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        cols = (["image", "total"] + [f"{n}" for n in names] + [f"{n}_mean_conf" for n in names]
                + [f"kind_{k}" for k in KINDS] + ["annotated_file"])
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({"image": r["image"], "total": r["total"], "annotated_file": r["annotated_file"],
                        **{n: r["counts"][n] for n in names},
                        **{f"{n}_mean_conf": r["mean_confidence"].get(n, "") for n in names},
                        **{f"kind_{k}": r["kinds"][k] for k in KINDS}})
    if args.json:
        print(json.dumps(results if len(results) != 1 else results[0], indent=2))
    else:
        print(f"model {detector.path.name} | conf >= {args.conf} | {len(results)} images | "
              f"annotated images and {csv_path.name} in {out_dir}")
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Count microplastics with a trained YOLOv8 model")
    p.add_argument("--source", required=True, help="image file or folder of images")
    p.add_argument("--model", default=None, help="best.pt or best.onnx (default: models/best.pt, then .onnx)")
    p.add_argument("--conf", type=float, default=0.25, help="minimum confidence (default 0.25)")
    p.add_argument("--imgsz", type=int, default=640, help="inference size (default 640, as trained)")
    p.add_argument("--out", default=str(OUT_DIR), help="folder for annotated images and CSV")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
