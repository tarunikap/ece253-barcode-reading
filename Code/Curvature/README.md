# Barcode curvature correction for warehouse drones

ECE 253 (Digital Image Processing), UC San Diego, Fall 2026 — Tarunika Ponnusamy
Part of the team project *Robust barcode reading for drone-based warehouse inventory under curvature, motion blur and low light*
(motion blur: Nisha Kumar, low light: Nishant Amit Sahasrabudhe). This repo is the **curvature** part.

## The problem

A barcode printed on a can or bottle wraps around it. Seen from the front, a point at arc length `s` on the label shows up at

```
x = c + R * sin(s / R)        (R = can radius, c = column of the can's axis)
```

so the bars near the edges get squeezed by `cos(s/R)` (half width at 60°). pyzbar reads the digits from bar-width ratios, so it fails,
even though the YOLO detector still finds the barcode (21 of our 22 photos).

## What we did

We keep the scanner from [Webcam-Barcode-Scanner](https://github.com/Tyan-Ng/Webcam-Barcode-Scanner) exactly as it is
(YOLOv5 crop → pyzbar) and add a correction step in between:

![pipeline](figures/fig_pipeline.png)

1. **Cleanup** (shared): rotate the bars upright (structure tensor), flatten the shading (local min/max stretch), resize, add a white margin.
2. Unwarp the label with one of three methods:
   - **M1 – cylinder unwarp** (`curvature/method1_cylinder.py`): invert `x = c + R sin(s/R)` and resample. R and c are unknown, so we try 37 guesses.
   - **M2 – TPS warp** (`curvature/method2_tps.py`): measure how the bars shift at 5 heights (cross-correlation), fit a thin-plate spline so all bars are vertical, then unwarp like M1. Helps when the camera looks down and the bars lean.
   - **M3 – learned estimator** (`curvature/method3_learned.py`): gradient-boosted trees look at how the bar spacing shrinks toward the edges and predict the view angle at the first and last bar, which gives R and c directly. One unwarp instead of a search. Trained only on synthetic barcodes.
3. pyzbar decodes. It only returns an EAN/UPC code when the check digit is right, so a wrong warp gets rejected and the next guess is tried. That's why there are no wrong reads.

![example](figures/fig_example.png)

## Results

**22 real phone photos** (13 barcodes on cans and bottles), same YOLO crop and same decoder for every row:

| Method | Decoded | Wrong reads | Time / photo |
|---|---|---|---|
| Repo as is | 3/22 (14%) | 0 | 0.1 s |
| Cleanup only | 7/22 (32%) | 0 | 0.2 s |
| M1 cylinder unwarp | **13/22 (59%)** | 0 | 2.9 s |
| M2 TPS warp | **13/22 (59%)** | 0 | 3.3 s |
| M3 learned | 11/22 (50%) | 0 | **0.6 s** |
| M1, M3 when M1 fails | 14/22 (64%) | 0 | – |

(times measured on a laptop CPU, one photo at a time)

**300 synthetic images** (wrap 0/45/60/70/80°, two code sizes, with and without camera tilt, 60 per angle):

| Wrap | Cleanup only | M1 | M2 | M3 |
|---|---|---|---|---|
| 0° | 93% | 93% | 93% | 93% |
| 45° | 68% | 97% | 97% | 97% |
| 60° | 22% | 68% | 72% | 70% |
| 70° | 0% | 47% | 52% | 45% |
| 80° | 0% | 0% | 10% | 5% |
| **all** | 37% | 61% | **65%** | 62% |

![wrap](figures/fig_wrap.png)

What we take from this:
- Undoing the curve is what matters: cleanup alone gets 32%, the unwarp gets 59% on real photos.
- M3 matches the search on synthetic data and is about 5× faster, but loses 2 real photos because it only saw synthetic training data.
- M2 is best when bars lean (camera above the can).
- Past ~75° of wrap the edge bars are under a pixel wide, and no warp can bring them back.

## Folder layout

```
curvature/            the methods
  preprocess.py         reading with pyzbar + cleanup
  method1_cylinder.py   M1
  method2_tps.py        M2
  method3_learned.py    M3 (features, model, prediction)
  synthetic.py          synthetic curved barcodes (test set + training data for M3)
scripts/
  run_real_photos.py      results on the 22 photos  -> results/real_results.csv
  make_synthetic_testset.py   writes the synthetic test set (fixed seeds)
  run_synthetic.py        results on the synthetic set -> results/synthetic_results.csv
  train_method3.py        trains M3 -> models/method3.pkl
  crop_with_yolo.py       makes the crops from the photos with the repo's YOLOv5
  make_figures.py         figures/
models/method3.pkl      trained M3
notebooks/run_in_colab.ipynb
```

The data is in `Dataset/Curvature/Test/` at the top of the repo:

```
real/photos         our 22 photos
real/crops          YOLO crops of them (21: YOLO missed one photo)
real/labels.csv     true digits
synthetic/          300 synthetic images + labels.csv (true digits, R, c)
```

M3 trains on synthetic images made on the fly, so there is no stored training set.

## How to run

Run from this folder (`Code/Curvature`):

```bash
sudo apt-get install libzbar0        # pyzbar needs the zbar library
pip install -r requirements.txt

python scripts/run_real_photos.py
python scripts/make_synthetic_testset.py
python scripts/run_synthetic.py
python scripts/make_figures.py
python scripts/train_method3.py       # optional, retrains M3 (~5 min)
```

Or open `notebooks/run_in_colab.ipynb` in Google Colab.

Note: the crops in `Dataset/Curvature/Test/real/crops` were made with the scanner repo's YOLOv5 model in Colab. To redo them,
clone that repo and run `scripts/crop_with_yolo.py` (needs torch).
