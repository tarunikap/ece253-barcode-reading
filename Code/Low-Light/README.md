# Barcode Reading for Drone-Based Warehouse Inventory under Low Light

ECE 253 (Digital Image Processing), UC San Diego, Fall 2026 — Nishant Amit Sahasrabudhe Part of the team project Robust barcode reading for drone-based warehouse inventory under low light, curvature and motion blur (motion blur: Nisha Kumar, curvature: Tarunika Ponnusamy).This is Low-light part.

Drones scanning warehouse inventory often capture 1D barcodes that are in dark. This project restores the barcode region **before** a fixed decoder (YOLOv5 localizer + pyzbar/ZBar), so any change in decode success comes from the restoration step alone. We implement a conventional and a learning-based method for each artifact, then combine them.

## Methods

| Artifact | Method 1 (conventional) | Method 2 (ML) |
|---|---|---|
| Low light | Multi-scale Retinex (MSRCR) + NLM | Zero-DCE++ + NLM |

## Results (barcode decode success rate)

| Artifact | Unprocessed | Best method | Result |
|---|---|---|---|
| Low light (52 images) | 19% | Retinex | 82% (Zero-DCE++: 80%) |

## Repository structure

```
code/
    Low-Light/
        lowlight_pipeline.ipynb      Retinex / Zero-DCE++ + NLM + YOLOv5 + pyzbar (Colab)
        gen_lowlight.py              low-light image generator script
        requirements.txt
        THIRD_PARTY.md                   credits and licences of external code
        results/                         comparison figures and decode/detection counts
    Dataset/
        Train/                          Training images (real+synthetic)
        Test/                           Testing images  (real+synthetic)
```

## How to run

1. Open a notebook in Google Colab:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/<your-repo>/blob/main/notebooks/lowlight_pipeline.ipynb)
2. Put your images in `input_images/` (or set `UPLOAD_NOW = True` in the settings cell to upload from your computer).
3. Run all cells. The notebook clones the external repositories listed in `THIRD_PARTY.md` at run time and writes results to `preprocessed_outputs/M1` (Retinex) and `preprocessed_outputs/M2` (Zero-DCE++).
4. The last cells print the number of detections and decodes for the unprocessed input, M1 and M2.

To run locally instead:
```bash
pip install -r requirements.txt
sudo apt-get install libzbar0      # needed by pyzbar (Linux); on macOS: brew install zbar
```

## Data

- **Real captures:** phone photos of product barcodes in varying low-light conditions.
- **Synthetic data:** generated in code with known ground truth (curved codes, blur kernels, low-light degradation). `data/synthetic_lowlight/gen_lowlight.py` reproduces the 100-image low-light set (seed 253).

## Reproducibility notes

- The detector and decoder are fixed (YOLOv5 from Webcam-Barcode-Scanner, pyzbar) for every experiment.
- Settings used in the low-light notebook are in its first code cell (Retinex scales, NLM strengths `NLM_H = 20` for detection and `NLM_H_CROP = 10` for the decode crop).
- Results depend on the exact image sets; the counts above are on our own test sets.

## Credits

This work builds on open-source code and pre-trained models, listed with licences in [THIRD_PARTY.md](THIRD_PARTY.md). Zero-DCE++ is for academic, non-commercial use.

## License

Our code is released under the MIT License (see `LICENSE`). Third-party code keeps its own licence.
