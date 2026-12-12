import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
"""Score Wiener + Ew (blind) vs no processing on the real motion-blur crops, and add the
NAFNet results from the Colab notebook. Reproduces Table 3 of the report.
Input : results/results_raw.csv (from run_final.py), data/sheet_layout.csv,
        results/nafnet_finetune_results.csv (from notebooks/nafnet_finetune_colab.ipynb)"""
import pandas as pd
raw = pd.read_csv(ROOT + '/results/results_raw.csv', dtype=str, keep_default_na=False)
lay = pd.read_csv(ROOT + '/data/sheet_layout.csv', dtype=str)
d = raw.merge(lay, on=['sheet', 'position'], how='left')
split = lambda s: [x for x in s.split(';') if x]
for col in ('raw', 'blind'):
    d[col + '_ok'] = [t in split(s) for t, s in zip(d.truth, d[col + '_set'])]
    d[col + '_wrong'] = [sum(x != t for x in split(s)) for t, s in zip(d.truth, d[col + '_set'])]
d.to_csv(ROOT + '/results/results_final.csv', index=False)
test = d[d.shutter.isin(['1/100', '1/50', '1/25'])]          # 195 blurred crops (sharp reference shots excluded)
print(test.groupby('shutter')[['raw_ok', 'blind_ok']].sum())
print('total', len(test), 'no processing', test.raw_ok.sum(), 'Wiener+Ew', test.blind_ok.sum(),
      'wrong (Wiener)', test.blind_wrong.sum())
nf = pd.read_csv(ROOT + '/results/nafnet_finetune_results.csv')
nf = nf[nf.shutter.isin(['1/100', '1/50', '1/25'])]
print('NAFNet zero-shot', int(nf.nafnet_zero_shot.sum()), '| fine-tuned', int(nf.nafnet_finetuned.sum()),
      '| Wiener or fine-tuned (fallback)', int((nf.wiener_ew | nf.nafnet_finetuned).sum()))
