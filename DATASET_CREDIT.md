# Dataset credit

## Microplastics Detection Sediment (used for the demo images)

The demo images in `data/demo/` (other than `data/demo/synthetic/`) and the labels in
`data/demo/ground_truth.csv` come from:

- **Dataset:** Microplastics Detection Sediment, version 3
- **Author:** Roboflow Universe user "Hina" (workspace `hina-tmh4j`)
- **URL:** https://universe.roboflow.com/hina-tmh4j/microplastics-detection-sediment
  (version used: https://universe.roboflow.com/hina-tmh4j/microplastics-detection-sediment/dataset/3)
- **Licence:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
- **Classes:** fiber, film, fragment, pallet (pellet)

Changes made for HydroLoop: 10 images were selected from the validation and test splits with
`vision/pick_demo_images.py`, and their YOLO labels were summarised into per-class counts in
`data/demo/ground_truth.csv` (pellets are counted as beads). The images themselves are unchanged;
the annotated versions in `captures/` are HydroLoop's own detections drawn on top of them.

## Also downloaded, not used in the demo

These are kept in `data/raw/` (git-ignored) for reference only:

- **Microplastics detection** (version 1) by workspace `microplasticstrial`:
  https://universe.roboflow.com/microplasticstrial/microplastics-detection-zve60. CC BY 4.0.
  Not used because every image is a close-up of a single particle.
- **Microplastic v2** (version 2) by workspace `research-new-things-m0fiq`:
  https://universe.roboflow.com/research-new-things-m0fiq/microplastic-v2-wowak. CC BY 4.0.
  Not used because almost no image has both fibre and fragment labels.

If you publish anything made with these images (a video, poster or report), include a credit line
such as:

> Microscope images: "Microplastics Detection Sediment" by Hina (Roboflow Universe), CC BY 4.0.
