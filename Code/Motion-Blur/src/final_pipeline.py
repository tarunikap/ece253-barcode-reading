import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, csv, glob, cv2, numpy as np

import real_pipeline as R
from PIL import Image, ExifTags
from pyzbar.pyzbar import decode

CODES = {r['true_string']: (r['code_id'], int(r['sheet'])) for r in csv.DictReader(open(ROOT + '/data/codes_15.csv'))}
KS = [1e-3, 3e-3, 1e-2, 3e-2]
TARGET_PPM = 4.0
T = {v: k for k, v in ExifTags.TAGS.items()}

def shutter(path):
    et = Image.open(path).getexif().get_ifd(0x8769).get(T['ExposureTime'])
    return f"1/{round(1/float(et))}"

def find_sheet(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    table = (H > 5) & (H < 35) & (S > 60)
    m = ((V > 170) & ~table).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    pts = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    s_, d_ = pts.sum(1), np.diff(pts, axis=1)[:, 0]
    tl, br, tr, bl = pts[np.argmin(s_)], pts[np.argmax(s_)], pts[np.argmin(d_)], pts[np.argmax(d_)]
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))); Hh = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), np.float32([[0, 0], [W, 0], [W, Hh], [0, Hh]]))
    g = cv2.cvtColor(cv2.warpPerspective(img, M, (W, Hh)), cv2.COLOR_BGR2GRAY)
    mm = int(0.04 * min(W, Hh)); g = g[mm:Hh - mm, mm:W - mm]
    if g.shape[0] > g.shape[1]: g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    return g.astype(float) / 255

def sheet_upright(img):
    s = find_sheet(img)
    gx = np.abs(np.diff(s, axis=1)).mean(); gy = np.abs(np.diff(s, axis=0)).mean()
    if gx > gy:                       # bars vertical -> rotate so codes become columns, bars horizontal
        s = cv2.rotate(s, cv2.ROTATE_90_CLOCKWISE)
    return s

def dec_any(u8):
    out = set()
    for im in (u8, cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        for r in decode(im): out.add(r.data.decode())
    return out

def process(path):
    img = cv2.imread(path)
    full_raw = dec_any(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))        # whole photo, no processing
    s = sheet_upright(img)
    boxes = R.find_codes(s)
    rows = []
    for k, (x0, x1, y0, y1) in enumerate(boxes):
        pad = int(0.25 * (y1 - y0)); crop = s[max(y0 - pad, 0):y1 + pad, x0:x1]
        prof, tilt = R.deskew_profile(crop)
        ppm = (y1 - y0) / 95
        sc = min(1.0, TARGET_PPM / ppm)
        p = cv2.resize(prof[None, :], None, fx=sc, fy=1, interpolation=cv2.INTER_AREA)[0] if sc < 1 else prof
        raw = R.dec(R.as_img(prof)) | dec_any((np.clip(crop, 0, 1) * 255).astype(np.uint8))
        scores = {(L, K): R.Ew(R.wiener1d(p, L, K)) for L in range(1, 41) for K in KS}
        Lb, Kb = min(scores, key=scores.get)
        f = R.wiener1d(p, Lb, Kb)
        blind = R.dec(R.as_img(f))
        rows.append(dict(position=k + 1, ppm=round(ppm, 2), raw=raw, blind=blind,
                         L_px_orig=round(Lb / sc, 1), L_mod=round(Lb / sc / ppm, 2), K=Kb, profile=p, restored=f))
    return full_raw, s, boxes, rows
