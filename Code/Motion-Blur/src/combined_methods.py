import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
"""
Combined-artifact pipeline pieces (grayscale, bars vertical).

E  low light  (Nishant):  Retinex (MSR; the colour-restoration part of MSRCR is a no-op in grayscale)
                          -> NLM denoise ; final Sauvola (window ~ 7w) is applied at the very end
U  curvature  (Tarunika, technique 1): inverse cylinder projection, x = c + R sin(s/R) inverted;
                          label edges give c and the projected half-width a; the wrap angle theta
                          (R = a / sin theta) is chosen blindly by the lowest bar-regularity score Ew
D  motion blur (Nisha):   fine-tuned NAFNet (pluggable; Wiener + Ew used only as a stand-in for testing)
"""
import sys, cv2, numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from skimage.filters import threshold_sauvola
from pyzbar.pyzbar import decode

import real_pipeline as RP

# ---------- helpers ----------
def band(g):                                   # rows that are inside the label (crop centre)
    h = g.shape[0]; return g[int(0.38 * h):int(0.62 * h)]

def profile(g):
    return band(g).mean(0)

def label_extent(p):
    s = cv2.GaussianBlur(p[None, :].astype(np.float32), (0, 0), 6)[0]
    n = len(s); bg = np.median(np.r_[s[:max(3, n // 25)], s[-max(3, n // 25):]]); hi = np.percentile(s, 97)
    on = np.flatnonzero(s > bg + 0.25 * (hi - bg))
    return (int(on[0]), int(on[-1])) if len(on) else (0, n - 1)

def module_width(p):
    x0, x1 = label_extent(p); return max((x1 - x0) / 117.0, 1.5)     # 95 modules + 2 x 11 quiet

def local_norm(p, win):
    win = max(3, int(win))
    lo, hi = minimum_filter1d(p, win), maximum_filter1d(p, win)
    return (p - lo) / np.maximum(hi - lo, 1e-3)

def ew_profile(p):
    """Ew on the label part of a 1D profile, after local contrast normalisation."""
    x0, x1 = label_extent(p)
    q = p[x0:x1 + 1]
    if len(q) < 60: return 9.0
    return RP.Ew(local_norm(q, 6 * (len(q) / 117.0)))

def dec_any(img):
    u = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    out = set()
    for im in (u, cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        for r in decode(im): out.add(r.data.decode())
    p = profile(img); out |= RP.dec(RP.as_img((p - p.min()) / (p.max() - p.min() + 1e-9)))
    return out

# ---------- E: low light ----------
def msr(g, scales=(15, 80, 250)):
    """Multi-scale Retinex. Scales are in MODULES (x module width in px), so the surround is always
    much wider than the bars and only slow illumination changes are removed."""
    g = g.astype(np.float32) + 0.05                      # offset like log(I + 1) on 0-255, keeps log(0) finite
    w = module_width(profile(g))
    r = np.mean([np.log(g) - np.log(cv2.GaussianBlur(g, (0, 0), s * w)) for s in scales], axis=0)
    lo, hi = np.percentile(r, 1), np.percentile(r, 99)
    return np.clip((r - lo) / (hi - lo + 1e-6), 0, 1)

def nlm(g):
    sigma = np.median(np.abs(np.diff(g, axis=1))) / 0.6745 / np.sqrt(2)
    h = float(np.clip(1.2 * sigma * 255, 3, 30))
    u = cv2.fastNlMeansDenoising((np.clip(g, 0, 1) * 255).astype(np.uint8), None, h=h, templateWindowSize=7, searchWindowSize=21)
    return u.astype(np.float32) / 255

def enhance(g):                                 # E without the final binarisation
    return nlm(msr(g))

def sauvola(g):
    w = module_width(profile(g))
    win = int(7 * w) | 1
    t = threshold_sauvola(g, window_size=max(win, 15), k=0.2)
    return (g > t).astype(np.float32)

# ---------- U: curvature ----------
def unwarp_theta(g, theta_deg):
    if theta_deg <= 0: return g
    p = profile(g); x0, x1 = label_extent(p)
    c, a = (x0 + x1) / 2.0, (x1 - x0) / 2.0
    th = np.deg2rad(theta_deg); R = a / np.sin(th)
    u = np.arange(-R * th, R * th, 1.0)
    xs = (c + R * np.sin(u / R)).astype(np.float32)
    map_x = np.tile(xs, (g.shape[0], 1)); map_y = np.tile(np.arange(g.shape[0], dtype=np.float32)[:, None], (1, len(xs)))
    lab = cv2.remap(g.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pad = int(0.12 * lab.shape[1])                       # keep a little margin either side
    left = cv2.remap(g.astype(np.float32), np.tile(np.linspace(max(x0 - pad, 0), x0, pad, dtype=np.float32), (g.shape[0], 1)),
                     map_y[:, :pad], cv2.INTER_LINEAR)
    right = cv2.remap(g.astype(np.float32), np.tile(np.linspace(x1, min(x1 + pad, g.shape[1] - 1), pad, dtype=np.float32), (g.shape[0], 1)),
                      map_y[:, :pad], cv2.INTER_LINEAR)
    return np.hstack([left, lab, right])

def unwarp(g, thetas=range(0, 81, 5)):
    best = min(thetas, key=lambda t: ew_profile(profile(unwarp_theta(g, t))))
    return unwarp_theta(g, best), best

# ---------- D: deblur (pluggable) ----------
def deblur_wiener(g):
    p = profile(g); p = (p - p.min()) / (p.max() - p.min() + 1e-9)
    sc = {(L, K): RP.Ew(RP.wiener1d(p, L, K)) for L in range(1, 26) for K in RP.KS}
    L, K = min(sc, key=sc.get)
    f = np.clip(RP.wiener1d(p, L, K), 0, 1)
    return np.tile(f, (g.shape[0], 1)).astype(np.float32)

# ---------- pipelines ----------
def run(g, order, deblur, binarize=False):
    """order: string over E, D, U applied left to right; optional Sauvola at the end."""
    info = {}
    for step in order:
        if step == 'E': g = enhance(g)
        elif step == 'N': g = nlm(g)
        elif step == 'R': g = msr(g)
        elif step == 'G': g = gain(g)
        elif step == 'D': g = deblur(g)
        elif step == 'U': g, info['theta'] = unwarp(g)
    if binarize: g = sauvola(g)
    return g, info

# ---------- improved curvature criterion: EAN-13 digit widths ----------
def edges_of(p):
    x0, x1 = label_extent(p); q = p[x0:x1 + 1].astype(np.float32)
    win = max(3, int(6 * len(q) / 117.0))
    lo, hi = minimum_filter1d(q, win), maximum_filter1d(q, win)
    grange = np.percentile(q, 98) - np.percentile(q, 2)
    thr = np.where(hi - lo > 0.35 * grange, (lo + hi) / 2, np.percentile(q, 98) - 0.5 * grange)
    q4 = cv2.resize(q[None, :], None, fx=4, fy=1, interpolation=cv2.INTER_CUBIC)[0]
    t4 = cv2.resize(thr[None, :].astype(np.float32), None, fx=4, fy=1, interpolation=cv2.INTER_LINEAR)[0]
    b = (q4 < t4).astype(np.int8)                          # 1 = bar
    e = np.flatnonzero(np.diff(b)) / 4.0
    if len(e) and b[0] == 1: e = e[1:]                     # background -> white margin, not a bar edge
    if len(e) and b[-1] == 1: e = e[:-1]
    return e

def digit_score(p):
    """EAN-13 = 3 guard + 6x4 + 5 guard + 6x4 + 3 guard elements = 59 elements, 60 edges.
    Each digit spans exactly 7 modules, so a correctly unwarped code has 12 equal digit widths.
    Score = coefficient of variation of the 12 digit widths (lower is better)."""
    e = edges_of(p)
    if len(e) != 60: return 9.0 + abs(len(e) - 60) / 60.0
    left = [e[3 + 4 * k + 4] - e[3 + 4 * k] for k in range(6)]
    right = [e[32 + 4 * k + 4] - e[32 + 4 * k] for k in range(6)]
    w = np.array(left + right)
    return float(w.std() / w.mean())

def unwarp(g, thetas=range(0, 81, 5)):
    sc = {t: digit_score(profile(unwarp_theta(g, t))) for t in thetas}
    best = min(sc, key=sc.get)
    if sc[best] >= 9.0:                                     # edges not clean enough: fall back to Ew
        best = min(thetas, key=lambda t: ew_profile(profile(unwarp_theta(g, t))))
    return unwarp_theta(g, best), best

# ---------- linear gain (keeps the blur model valid) ----------
def gain(g):
    lo, hi = np.percentile(g, 1), np.percentile(g, 99.5)
    return np.clip(0.05 + 0.9 * (g - lo) / max(hi - lo, 1e-3), 0, 1).astype(np.float32)

def crop_label_rows(g):                          # stand-in for the YOLO crop: keep the label's rows
    H = g.shape[0]; return g[int(H / 6) + 4:int(5 * H / 6) - 4]

def bar_average(g):
    """Average along the bars (vertical) and repeat: a LINEAR denoise that keeps the blur model valid."""
    p = g[8:-8].mean(0) if g.shape[0] > 40 else g.mean(0)   # all label rows (the crop is the label)
    return np.tile(p, (g.shape[0], 1)).astype(np.float32)
