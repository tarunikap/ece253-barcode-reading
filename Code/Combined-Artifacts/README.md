# ECE 253 — Robust 1D barcode reading: combined artifacts

This repository holds the **combined-artifact** pipeline of our
ECE 253 final project (individual artifact code is in the team repository). Every number in the combined sections of the report can be reproduced with the commands below.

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
  Combined-Artifacts/
    src/            all Python code (run from the repo root, e.g. python src/run_final.py)
    notebooks/      Colab notebooks: NAFNet fine-tuning and zero-shot evaluation (GPU)
    results/        CSV/JSON outputs used in the report
    figures/        report figures (Figs. 5, 6 and the real combined-artifact figures)
    weights/        put the NAFNet checkpoint here
Dataset/
  Combined-Artifacts/
    combined_synth/labels.csv                labels of the 45 synthetic combined-artifact images (images: regenerate, see below)
    real_combined/                           11 real phone photos of curved labels in dim light with hand-motion blur
```

## Combined artifacts (report Sec. 4.5, Table 5)
| File | What it does |
|---|---|
| `src/make_combined.py` | generates the 45 synthetic images (15 codes × mild/medium/strong curvature + blur + low light); deterministic |
| `src/combined_methods.py` | all steps: linear gain, bar averaging, Retinex (MSR) + NLM, inverse cylinder unwarp (θ from EAN-13 digit widths), Sauvola |
| `src/nafnet_local.py` | CPU NAFNet inference with the fine-tuned weights |
| `src/run_combined_naf.py`, `src/run_combined_naf_avg.py`, `src/run_retinex_check.py` | the orderings in Table 5 |
| `src/real_photos_run.py`, `src/real_photos_cfg.py` | the 11 real photos: hand-annotated bar boxes, printed digits as ground truth, six crops per method |
| `src/make_steps_retinex.py`, `src/fig*.py` | report figures |

```bash
python src/make_combined.py                      # → data/combined_synth/*.png
python src/run_retinex_check.py                  # best pipeline (gain → avg → NAFNet → unwarp → Retinex+NLM): 34/45
python src/run_combined_naf.py; python src/run_combined_naf_avg.py   # other orderings
python src/real_photos_run.py ",GADUEN" res_main.json             # real photos: no processing 0/11, pipeline 4/11
python src/real_photos_run.py "EN,U,D,ENADU" res_other.json       # single fixes and Retinex-first: 0/11
```
Step codes: `G` gain, `A` average along bars, `D` NAFNet deblur, `U` unwarp, `E` Retinex, `N` NLM.
A code counts as read only if pyzbar's output (checksum-valid) matches the true digits; any other output is a wrong decode.
