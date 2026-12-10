# HydroLoop results summary

_Generated 2026-12-10 by `vision/results_summary.py`._

## Results

| Method | Data | Count agreement % | MAE | Fibre recall (classed as fibre) | Fibre found as any type |
|---|---|---|---|---|---|
| OpenCV | Dataset images - NOT held-out (dataset is a few slides photographed repeatedly) | 82.0% | 2.6 | 26.3% | 64.9% |
| YOLO | Dataset images - NOT held-out (dataset is a few slides photographed repeatedly) | 87.2% | 1.9 | 100.0% | 100.0% |
| OpenCV | Not possible - no independent images in this dataset | - | - | - | - |
| YOLO | Not possible - no independent images in this dataset | - | - | - | - |

- **Count agreement %** = mean over images of max(0, 1 - |detected - true| / true) x 100.
  **MAE** = mean absolute error in particles per image.
- **Fibre recall (classed as fibre)** = share of labelled fibres matched by a detection the method called a
  fibre (detection box centre inside the label box). **Found as any type** ignores the class.
- Demo set: 10 images from the dataset's valid/test splits (`data/demo/`), labels from the dataset (all 4 classes).
- OpenCV: classical image processing, never trained, v0 settings. YOLO: YOLOv8n fine-tuned from COCO-pretrained
  weights on this dataset in Colab (up to 50 epochs, early stopping).

## Why there is no fair test on the dataset

We tried to build a fair test set from the dataset's **test split only** and remove any test image
that is a near-duplicate of a train/valid image (perceptual hash, phash). Result: **55 of 55
test images were near-duplicates, so all of them would be removed: no independent test images remain.**

- **64-bit phash, whole image** (threshold 8): 55/55 test images are within
  8 of a train/valid image (nearest distance median 0). But this hash is
  too coarse for these photos: *different* test photos are only 0-6 apart,
  because the black surround and the bright oval dominate it.
- **256-bit phash of the lit view only** (surround cropped away, threshold 4): this hash does separate
  different photos (median 8 apart), yet 55/55 test images still have a
  train/valid image within 2 (median 0). Side by side these
  are the same slide with the same particles in the same places.
- Conclusion: the dataset is a small number of slides photographed many times, and copies of every
  test scene are in the training data. Any split of it (by folder or by scene) is leaky.

## Held-out: our own samples

_Pending: no photos yet. Add photos and hand counts to `data/own/` (see `data/own/README.md`), then run `python vision/compare_own.py`._

## Limitations (honest note)

- **YOLO's dataset numbers are not a measure of skill.** It was trained on near-copies of the demo slides,
  so its 100% fibre recall mostly shows it remembers these exact particles.
- **OpenCV's dataset numbers are fairer but not perfect.** It was never trained, but its settings were
  adjusted once while looking at these images (ignoring the dark microscope surround).
- **Only 10 images showing about 4 distinct scenes**, all from one microscope setup. Small sample, no error bars.
- **Count agreement can hide mistakes**: missed particles and false detections cancel out. OpenCV finds only about
  a quarter of fibres as fibres, and mostly misses translucent beads and films.
- **"Suspected" microplastics only**: neither method can tell plastic from other particles (sand, fibres
  of natural origin). That needs a stain (Nile Red, fluor mode) or spectroscopy.
- Phone photos of real HydroLoop samples will look different from these microscope images; expect both
  methods, especially YOLO, to change there.

## Dataset credit

Microscope images and labels: "Microplastics Detection Sediment" by Hina (workspace `hina-tmh4j`), Roboflow Universe, https://universe.roboflow.com/hina-tmh4j/microplastics-detection-sediment, licensed CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Images are unchanged; annotations drawn on them are HydroLoop's own detections.
