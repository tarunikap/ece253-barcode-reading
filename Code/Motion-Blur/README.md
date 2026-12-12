# ECE 253 — Robust 1D barcode reading: motion blur

This repository holds the **motion-blur** method'd pipeline of our
ECE 253 final project (curvature and low-light code is in the team repository). Every number in the
motion-blur section of the report can be reproduced with the commands below.

## Setup
```bash
pip install -r requirements.txt
sudo apt install libzbar0        # macOS: brew install zbar
```
Download the fine-tuned NAFNet weights (~270 MB, too large for GitHub) and place them at
`weights/nafnet_barcode_finetuned.pth`:
**Weights:** <ADD GOOGLE DRIVE LINK HERE>

## Repository layout
```
Code/
  Motion-Blur/
    src/            all Python code (run from the repo root, e.g. python src/run_final.py)
    notebooks/      Colab notebooks: NAFNet fine-tuning and zero-shot evaluation (GPU)
    results/        CSV/JSON outputs used in the report
    figures/        report figures (Figs. 5, 6 and the real combined-artifact figures)
    weights/        put the NAFNet checkpoint here
Dataset/
  Motion-Blur/
    Test/
      data/
        codes_15.csv, print_sheets_15codes.pdf   the 15 printed EAN-13 test codes
        sheet_layout.csv                         code at each position of each printed sheet
        motion_raw/                              39 hand-held photos of the sheets (1/100, 1/50, 1/25 s) + sharp references
        nafnet_crops/                            the same codes as crops at 4 px/module (NAFNet input) + labels
```

## Motion blur (report Sec. 2.2, 4.3, Table 3)
| File | What it does |
|---|---|
| `src/real_pipeline.py` | shared helpers: profile extraction, 1D Wiener filter, E_w regularity score, decoding |
| `src/final_pipeline.py` | finds the sheet and the 5 codes in a photo, averages along the bars, blind (L, K) search by lowest E_w |
| `src/run_final.py` | runs no-processing and Wiener + E_w on all photos → `results/results_raw.csv` |
| `src/score_motion_blur.py` | scores against the printed codes → Table 3 (30% / 88%, and NAFNet 32% / 95%, fallback 194/195) |
| `notebooks/nafnet_finetune_colab.ipynb` | fine-tunes NAFNet (GoPro init) on synthetic EAN-13 blur, evaluates on `data/nafnet_crops` |
| `notebooks/nafnet_zero_shot_colab.ipynb` | zero-shot NAFNet baseline |
| `src/build_ft_nb.py`, `src/build_nb.py` | generate the two notebooks; `src/nafnet_arch_src.py` is the NAFNet architecture |
| `src/make_barcodes.py` | renders EAN-13 codes and the printable test sheets |

```bash
python src/run_final.py          # Wiener + E_w on the 39 photos (CPU, a few minutes)
python src/score_motion_blur.py  # prints the Table 3 numbers
```
