import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, csv, cv2, time, numpy as np

import combined_methods as C, nafnet_local as N
PIPES = [('Gain -> bar-average -> NAFNet -> unwarp', 'GADU', False), ('Gain -> bar-average -> NAFNet -> unwarp + Sauvola', 'GADU', True), ('Gain -> bar-average -> unwarp -> NAFNet', 'GAUD', False)]
cache = {}
def step(g, s, key):
    k = key + s
    if k not in cache:
        if s == 'E': out = C.enhance(g)
        elif s == 'N': out = C.nlm(g)
        elif s == 'G': out = C.gain(g)
        elif s == 'D': out = N.nafnet(g)
        elif s == 'U': out = C.unwarp(g)
        elif s == 'A': out = C.bar_average(g)
        cache[k] = out
    return cache[k]
rows = [r for r in csv.DictReader(open(ROOT + '/data/combined_synth/labels.csv')) if r['version'] == 'combined']
res = []; t0 = time.time()
for i, r in enumerate(rows):
    g0 = C.crop_label_rows(cv2.imread(ROOT + '/data/combined_synth/' + r['file'], 0).astype(np.float32) / 255)
    cache.clear()
    for name, order, bz in PIPES:
        g, key, theta = g0, r['file'] + ':', ''
        for s in order:
            out = step(g, s, key); key += s
            if s == 'U': g, theta = out
            else: g = out
        if bz: g = C.sauvola(g)
        got = C.dec_any(g)
        res.append(dict(file=r['file'], severity=r['severity'], pipeline=name, ok=r['true_string'] in got,
                        wrong=len(got - {r['true_string']}), theta=theta))
    print(f'{i+1}/45 done, {time.time()-t0:.0f}s', flush=True)
with open(ROOT + '/results/combined_results_nafnet_avg.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(res[0])); w.writeheader(); w.writerows(res)
print('--- deblur = fine-tuned NAFNet ---')
for name, *_ in PIPES:
    R = [x for x in res if x['pipeline'] == name]
    by = {lev: sum(x['ok'] for x in R if x['severity'] == lev) for lev in ('mild', 'medium', 'strong')}
    print(f"{name:38s} {by}  total {sum(x['ok'] for x in R)}/45  wrong {sum(x['wrong'] for x in R)}")
