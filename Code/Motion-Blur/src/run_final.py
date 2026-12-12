import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, csv, glob, pickle, numpy as np

import final_pipeline as P
out = []; keep = {}
for f in sorted(glob.glob(ROOT + '/data/motion_raw/*.jpeg')):
    name = f.split('/')[-1][:-5]; sh = P.shutter(f)
    full_raw, s, boxes, rows = P.process(f)
    found = set(full_raw) | set().union(*[r['raw'] | r['blind'] for r in rows])
    valid = [c for c in found if c in P.CODES]
    sheets = [P.CODES[c][1] for c in valid]
    sheet = max(set(sheets), key=sheets.count) if sheets else None
    for r in rows:
        keep[(name, r['position'])] = (r['profile'], r['restored'])
        out.append(dict(image=name, shutter=sh, sheet=sheet, position=r['position'], ppm=r['ppm'],
                        raw_set=';'.join(sorted(r['raw'])), blind_set=';'.join(sorted(r['blind'])),
                        L_px=r['L_px_orig'], L_mod=r['L_mod'], K=r['K'],
                        full_photo_raw=';'.join(sorted(full_raw))))
    print(name, sh, 'sheet', sheet, 'full-photo raw:', len(full_raw), '| crops raw', sum(bool(r['raw']) for r in rows),
          'blind', sum(bool(r['blind']) for r in rows), '| L_mod', [r['L_mod'] for r in rows], flush=True)
with open(ROOT + '/results/results_raw.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
pickle.dump(keep, open(ROOT + '/results/profiles.pkl', 'wb'))
