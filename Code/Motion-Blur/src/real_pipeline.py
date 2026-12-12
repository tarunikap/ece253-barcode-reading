import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
"""
Real-photo motion-blur evaluation for the ECE 253 printed sheet.
For each photo: find the sheet, find the 5 codes, deskew, average along the bars
(1D profile), then compare:
  raw         - pyzbar on the raw crop / raw profile
  oracle      - Wiener over an (L, K) grid, success if ANY setting decodes (upper bound)
  blind (Ew)  - Wiener with the (L, K) that minimizes bar-regularity Ew (no decoder used)
Usage: python real_pipeline.py img1.jpg img2.jpg ...
"""
import sys, csv, cv2, numpy as np
from pyzbar.pyzbar import decode

CODES = ["4006381333931", "5901234123457", "8712345678906",
         "9780201379624", "0012345678905"]
KS = [1e-3, 3e-3, 1e-2, 3e-2]


def find_sheet(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] < 40) & (hsv[..., 2] > 170)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    pts = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
    s_, d_ = pts.sum(1), np.diff(pts, axis=1)[:, 0]
    tl, br, tr, bl = pts[np.argmin(s_)], pts[np.argmax(s_)], pts[np.argmin(d_)], pts[np.argmax(d_)]
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]),
                                    np.float32([[0, 0], [W, 0], [W, H], [0, H]]))
    g = cv2.cvtColor(cv2.warpPerspective(img, M, (W, H)), cv2.COLOR_BGR2GRAY)
    m = int(0.04 * min(W, H))                       # trim table edge
    g = g[m:H - m, m:W - m]
    if g.shape[0] > g.shape[1]: g = cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE)
    return g.astype(float) / 255


def find_codes(s):
    H, W = s.shape
    bg = np.median(s)
    dark = (s < bg - 0.12).astype(float)
    colp = cv2.GaussianBlur(dark.mean(0)[None, :], (1, 9), 0)[0]
    on = colp > 0.12
    runs, i = [], 0
    while i < W:
        if on[i]:
            j = i
            while j < W and on[j]: j += 1
            runs.append((i, j)); i = j
        else: i += 1
    runs = sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:5]
    runs = sorted(runs)
    boxes = []
    incode = np.zeros(W, bool)
    for x0, x1 in runs: incode[max(x0 - 10, 0):x1 + 10] = True
    gaprow = dark[:, ~incode].mean(1)                  # darkness outside the codes
    for x0, x1 in runs:
        xa, xb = x0 + (x1 - x0) // 4, x1 - (x1 - x0) // 4
        rowp = dark[:, xa:xb].mean(1) * (gaprow < 0.2)
        k = max(3, int(0.08 * H)) | 1
        sm = cv2.blur(rowp[:, None], (1, k))[:, 0] > 0.08
        best, i = (0, 0), 0
        while i < H:                                   # longest dark run = the code
            if sm[i]:
                j = i
                while j < H and sm[j]: j += 1
                if j - i > best[1] - best[0]: best = (i, j)
                i = j
            else: i += 1
        y0, y1 = best
        ys = np.flatnonzero(rowp[y0:y1] > 0.15)
        boxes.append((x0, x1, y0 + ys.min(), y0 + ys.max()))
    hs = np.median([b[3] - b[2] for b in boxes]); ws = np.median([b[1] - b[0] for b in boxes])
    y0m = int(np.median([b[2] for b in boxes])); y1m = int(np.median([b[3] for b in boxes]))
    fixed = []
    for x0, x1, y0, y1 in boxes:
        if x1 - x0 > 1.3 * ws: x0 = int(x1 - ws)              # merged with sheet edge
        if y1 - y0 < 0.85 * hs: y0, y1 = y0m, y1m             # truncated
        fixed.append((x0, x1, int(y0), int(y1)))
    return fixed


def deskew_profile(crop):
    """bars are horizontal in the crop -> profile along y; search small tilt."""
    best = None
    h, w = crop.shape
    for a in np.arange(-4, 4.01, 0.25):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        r = cv2.warpAffine(crop, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        p = r[:, int(0.15 * w):int(0.85 * w)].mean(1)
        v = np.var(np.diff(p))
        if best is None or v > best[0]: best = (v, a, p)
    p = best[2]
    return (p - p.min()) / (p.max() - p.min() + 1e-9), best[1]


def wiener1d(p, L, K, pad=300):
    p = np.pad(p, pad, mode="edge"); n = len(p)
    h = np.zeros(n); h[:L] = 1 / L; h = np.roll(h, -(L // 2))
    H = np.fft.fft(h)
    return np.real(np.fft.ifft(np.conj(H) / (abs(H) ** 2 + K) * np.fft.fft(p)))[pad:-pad]


def as_img(p, up=3):
    q = cv2.resize(np.tile(p, (80, 1)), None, fx=up, fy=1, interpolation=cv2.INTER_CUBIC)
    return (np.clip(q, 0, 1) * 255).astype(np.uint8)


def dec(u):
    out = set()
    for im in (u, cv2.threshold(u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        for r in decode(im): out.add(r.data.decode())
    return out


def Ew(p, up=3):
    q = cv2.resize(p[None, :], None, fx=up, fy=1, interpolation=cv2.INTER_CUBIC)[0]
    t = (np.percentile(q, 5) + np.percentile(q, 95)) / 2
    e = np.flatnonzero(np.diff((q > t).astype(int)))
    if len(e) < 50: return 9.0
    b = np.diff(e); w0 = (e[-1] - e[0]) / 95
    best = 9.0
    for f in np.linspace(0.9, 1.1, 41):
        r = b / (w0 * f)
        best = min(best, np.mean((r - np.round(r)) ** 2 + (np.round(r) == 0)))
    return best


def run(path, writer):
    img = cv2.imread(path)
    s = find_sheet(img)
    boxes = find_codes(s)
    name = path.split("/")[-1]
    for k, (x0, x1, y0, y1) in enumerate(boxes):
        pad = int(0.25 * (y1 - y0))
        crop = s[max(y0 - pad, 0):y1 + pad, x0:x1]
        prof, tilt = deskew_profile(crop)
        ppm = (y1 - y0) / 95
        raw = dec((np.clip(crop, 0, 1) * 255).astype(np.uint8)) | dec(as_img(prof))
        Lmax = int(min(80, 8 * ppm + 10))
        oracle, scores = {}, {}
        for L in range(1, Lmax + 1):
            for K in KS:
                f = wiener1d(prof, L, K)
                scores[(L, K)] = Ew(f)
                for g in dec(as_img(f)): oracle.setdefault(g, []).append(L)
        Lb, Kb = min(scores, key=scores.get)
        blind = dec(as_img(wiener1d(prof, Lb, Kb)))
        allg = raw | set(oracle) | blind
        valid = [g for g in allg if g in CODES]
        truth = valid[0] if valid else f"pos{k+1}?"
        wrong = [g for g in allg if g not in CODES]
        oL = sorted(set(oracle.get(truth, [])))
        row = dict(image=name, position=k + 1, true=truth, px_per_module=round(ppm, 2),
                   tilt_deg=tilt, raw_ok=truth in raw, oracle_ok=truth in oracle,
                   oracle_L=f"{oL[0]}-{oL[-1]}" if oL else "", blind_L=Lb, blind_K=Kb,
                   blind_ok=truth in blind, wrong_decodes=";".join(wrong))
        writer.writerow(row)
        print(row)


if __name__ == "__main__":
    out = open("real_results.csv", "w", newline="")
    cols = ["image", "position", "true", "px_per_module", "tilt_deg", "raw_ok", "oracle_ok",
            "oracle_L", "blind_L", "blind_K", "blind_ok", "wrong_decodes"]
    w = csv.DictWriter(out, cols); w.writeheader()
    for p in sys.argv[1:]: run(p, w)
    out.close()
