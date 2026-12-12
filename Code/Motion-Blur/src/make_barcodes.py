import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
"""
ECE 253 motion-blur data prep.
  1) print_sheet.pdf  - 5 EAN-13 codes to print (with IDs + digits)
  2) synthetic/       - 5 codes x 4 blur lengths (L = 1,2,3,4 modules), horizontal, + noise
                         plus the clean originals and labels.csv

pip install python-barcode numpy opencv-python pillow pyzbar
python make_barcodes.py
"""
import csv, os
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import barcode

CODES = ["4006381333931", "5901234123457", "8712345678906",
         "9780201379624", "0012345678905"]          # valid EAN-13 check digits
W0 = 4            # pixels per module in synthetic images
QUIET = 11        # quiet zone (modules) each side
H = 160           # bar height (px)
L_MODULES = [1, 2, 3, 4]
NOISE_SIGMA = 0.01
rng = np.random.default_rng(0)


def modules(code):
    """95-module bit string for an EAN-13 code."""
    return barcode.get("ean13", code[:12]).build()[0]


def render(code, w0, h, quiet=QUIET):
    bits = np.array([int(b) for b in modules(code)])
    row = np.concatenate([np.zeros(quiet), bits, np.zeros(quiet)])
    row = np.repeat(row, w0)
    img = np.tile(1.0 - row, (h, 1))                # bars black (0), spaces white (1)
    pad = np.ones((h // 4, img.shape[1]))
    return np.vstack([pad, img, pad])


def line_psf(L, theta_deg=0.0):
    L = max(int(round(L)), 1)
    k = np.zeros((L + 2, L + 2)); c = (L + 1) / 2
    t = np.deg2rad(theta_deg)
    for s in np.linspace(-(L - 1) / 2, (L - 1) / 2, L * 4):
        k[int(round(c + s * np.sin(t))), int(round(c + s * np.cos(t)))] = 1
    return k / k.sum()


def print_sheet(path="print_sheet.pdf"):
    w0p, hp = 12, 300                                # big modules for printing
    tiles = []
    for i, code in enumerate(CODES):
        im = Image.fromarray((render(code, w0p, hp) * 255).astype(np.uint8))
        canvas = Image.new("L", (im.width, im.height + 60), 255)
        canvas.paste(im, (0, 0))
        d = ImageDraw.Draw(canvas)
        try:
            f = ImageFont.truetype("DejaVuSans.ttf", 36)
        except OSError:
            f = ImageFont.load_default()
        d.text((20, im.height + 10), f"code{i+1:02d}   {code}", fill=0, font=f)
        tiles.append(canvas)
    W = max(t.width for t in tiles) + 100
    Hs = sum(t.height for t in tiles) + 60 * (len(tiles) + 1)
    sheet = Image.new("L", (W, Hs), 255)
    y = 60
    for t in tiles:
        sheet.paste(t, (50, y)); y += t.height + 60
    sheet.save(path, resolution=150)
    print("wrote", path)


def synthetic(out="synthetic"):
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, code in enumerate(CODES):
        clean = render(code, W0, H)
        cv2.imwrite(f"{out}/code{i+1:02d}_clean.png", (clean * 255).astype(np.uint8))
        for Lm in L_MODULES:
            L = Lm * W0
            g = cv2.filter2D(clean, -1, line_psf(L, 0), borderType=cv2.BORDER_REPLICATE)
            g = np.clip(g + rng.normal(0, NOISE_SIGMA, g.shape), 0, 1)
            name = f"code{i+1:02d}_L{Lm}mod.png"
            cv2.imwrite(f"{out}/{name}", (g * 255).astype(np.uint8))
            rows.append([name, code, Lm, L, 0, NOISE_SIGMA, W0])
    with open(f"{out}/labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "true_string", "L_modules", "L_px", "theta_deg", "noise_sigma", "w0_px"])
        w.writerows(rows)
    print(f"wrote {len(rows)} blurred images + {len(CODES)} clean to {out}/")


def decode_check(out="synthetic"):
    try:
        from pyzbar.pyzbar import decode
    except ImportError:
        print("pyzbar not installed; skipping decode check"); return
    with open(f"{out}/labels.csv") as fh:
        for r in csv.DictReader(fh):
            res = decode(cv2.imread(f"{out}/{r['file']}", 0))
            got = res[0].data.decode() if res else None
            print(f"{r['file']:22s} L={r['L_modules']}mod  ->  {got}  "
                  f"{'OK' if got == r['true_string'] else 'FAIL'}")


def capture_log(path="real_capture_log.csv"):
    """Pre-filled log for the 20 real blurred shots + 10 sharp refs."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "code_id", "true_string", "distance_m", "shutter", "motion", "notes"])
        for i, code in enumerate(CODES):
            for d in ["0.5", "1.5"]:
                for s in ["1-250", "1-30", "1-8"]:
                    mot = "none" if s == "1-250" else "horiz"
                    w.writerow([f"code{i+1:02d}_d{d}_s{s}_{mot}.jpg", f"code{i+1:02d}",
                                code, d, s.replace("-", "/"), mot, ""])
    print("wrote", path)


if __name__ == "__main__":
    print_sheet()
    synthetic()
    capture_log()
    decode_check()
