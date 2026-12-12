# Robust barcode reading for drone-based warehouse inventory

ECE 253 (Digital Image Processing) final project, UC San Diego, Fall 2026

Tarunika Ponnusamy (curvature), Nisha Kumar (motion blur), Nishant Amit Sahasrabudhe (low light)

Report: [ECE_253_Project_Report.pdf](ECE_253_Project_Report.pdf)

## What this is

Inventory drones have to read 1D barcodes from bad images. We look at three things that break decoding: labels curved around cans and bottles, motion blur, and low light, and then all three together. Every method sits between the same YOLOv5 crop and the same pyzbar decoder from [Webcam-Barcode-Scanner](https://github.com/Tyan-Ng/Webcam-Barcode-Scanner), so any change in decode rate comes from the fix alone.

## Results (decode success rate)

| Artifact | No processing | Best method | Best result |
|---|---|---|---|
| Curvature (22 real photos) | 14% | Cylinder unwarp / TPS warp | 59% |
| Low light (52 images) | 19% | Multi-scale Retinex + NLM | 82% |
| Motion blur (195 codes) | 30% | Fine-tuned NAFNet | 95% |
| Combined (45 images) | 9% | Blur, then curvature, then low light | 76% |

## Layout

```
Code/
  Curvature/             cylinder unwarp, TPS warp, learned estimator
  Motion-Blur/           Wiener + E_w, fine-tuned NAFNet
  Low-Light/             multi-scale Retinex, Zero-DCE++
  Combined-Artifacts/    the combined pipeline and stage-order tests
Dataset/
  Curvature/  Motion-Blur/  Low-Light/  Combined-Artifacts/
    Train/  Test/        Images.txt in each says what is there
ECE_253_Project_Report.pdf
```

## Setup

```bash
git clone https://github.com/tarunikap/ece253-barcode-reading.git
cd ece253-barcode-reading
pip install -r requirements.txt
sudo apt install libzbar0        # pyzbar needs this; on macOS: brew install zbar
```

Each folder in `Code/` has its own README with the exact commands to reproduce its numbers. The fine-tuned NAFNet weights are too big for GitHub; the download link is in `Code/Motion-Blur/README.md`.

## Third-party code

We use some outside code and models (YOLOv5, pyzbar, NAFNet, Zero-DCE++, a Retinex implementation). See [THIRD_PARTY.md](THIRD_PARTY.md).
