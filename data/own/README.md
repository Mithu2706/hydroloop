# Our own samples (held-out test set)

These photos are the only truly independent test of HydroLoop: neither the OpenCV counter
nor the YOLO model has seen them. Put the photos in this folder and fill in `ground_truth.csv`.

## 1. Photographing samples

- **Background:** plain white (filter paper, printer paper or a white tile). No texture or lines.
- **Angle:** straight top-down, phone parallel to the paper.
- **Distance:** phone **10–15 cm** above the sample. Tap the screen to focus on the particles.
- **Light:** even, bright, from above or both sides (a desk lamp on each side works). Daylight
  near a window is fine. Turn the flash **off**.
- **No shadows:** keep your hand and phone from casting a shadow; check the corners of the photo.
- **Amount:** **5–40 particles per photo.** Spread them so they don't touch or overlap.
  Too few gives a noisy agreement number; too many makes hand-counting unreliable.
- **Scale:** in **one** photo, put a ruler (mm marks) next to the particles at the same height,
  so we can work out microns per pixel for `--um-per-px`.
- **Variety:** aim for about 10 photos, with fibres and fragments in most of them. A couple of clean
  "blank" photos (white background, no particles) are useful as baseline controls.
- **Files:** JPG or PNG, straight from the phone (no filters, no cropping needed).
  Use simple names without spaces, e.g. `sample01.jpg`, `inlet_02.jpg`, `outlet_02.jpg`.

## 2. Hand-counting

Count **before** running HydroLoop on a photo, so the software's answer can't influence you.

1. Open the photo full-size and zoom in (or print it).
2. Work in strips: top to bottom, left to right. Mark each particle as you count it
   (a dot in Paint/Photos markup, or a pen tick on a printout) so nothing is counted twice.
3. Classify each particle:
   - **fibre:** long and thin, at least about **4× longer than it is wide** (threads, hairs-like strands),
     even if curled.
   - **fragment:** everything else (irregular pieces, flakes, films, beads/pellets).
4. Touching particles: count each particle you can tell apart separately, and write it in `notes`.
5. Not sure if something is plastic, dust or a shadow? Leave it out and mention it in `notes`.
6. Ideally a second person counts too; if the counts differ by more than 1–2, recount together.

## 3. Filling in `ground_truth.csv`

One row per photo:

| column | meaning |
|---|---|
| `filename` | exact file name in this folder, e.g. `sample01.jpg` |
| `total` | all particles you counted (`fibres + fragments`) |
| `fibres` | particles you classed as fibres |
| `fragments` | everything else |
| `notes` | anything unusual: touching particles, unsure items, ruler photo, inlet/outlet |

**Delete the `EXAMPLE_sample01.jpg` row** before running the comparison. Rows whose photo isn't
in this folder are skipped with a warning.

When the photos and counts are ready, run the held-out comparison:

    python vision/compare_own.py

It runs the OpenCV counter (v0 settings), the counter with the tuned settings in
`vision/best_params.json` ("Tuned", tuned on the dataset images, never on these photos) and YOLO.
It saves annotated images to `captures/own/opencv/`, `captures/own/tuned/` and `captures/own/yolo/`,
side-by-side images to `captures/video/own_<name>.png`, the numbers to `captures/own_comparison.csv`,
and adds a "Held-out: our own samples" section to `captures/RESULTS_SUMMARY.md`.

Don't tune on these photos (`vision/tune.py --images data/own`) before running the comparison you
report: settings tuned on the same photos make that photo set in-sample, and the summary will
label the Tuned row "NOT held-out".

Note: the YOLO model was trained on microscope images, while these will be phone photos on white
paper, so expect it to do worse here than on the dataset images. That is exactly what this test
is for.
