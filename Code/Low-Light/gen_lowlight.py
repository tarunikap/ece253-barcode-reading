"""Synthetic low-light EAN-13 barcode dataset generator (seeded, reproducible)."""
import os, csv, random, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from pyzbar import pyzbar

SEED = 253
rng = np.random.default_rng(SEED); random.seed(SEED)
OUT = "lowlight_synthetic"   # output folder (created next to the script)
os.makedirs(f"{OUT}/images", exist_ok=True)
os.makedirs(f"{OUT}/clean", exist_ok=True)

L = ["0001101","0011001","0010011","0111101","0100011","0110001","0101111","0111011","0110111","0001011"]
G = ["0100111","0110011","0011011","0100001","0011101","0111001","0000101","0010001","0001001","0010111"]
R = ["1110010","1100110","1101100","1000010","1011100","1001110","1010000","1000100","1001000","1110100"]
PAR = ["LLLLLL","LLGLGG","LLGGLG","LLGGGL","LGLLGG","LGGLLG","LGGGLL","LGLGLG","LGLGGL","LGGLGL"]

def checksum(d12):
    s = sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(d12))
    return str((10 - s % 10) % 10)

def ean13_bits(code):
    first = int(code[0]); par = PAR[first]
    bits = "101"
    for i, ch in enumerate(code[1:7]):
        bits += (L if par[i] == "L" else G)[int(ch)]
    bits += "01010"
    for ch in code[7:]:
        bits += R[int(ch)]
    return bits + "101"

def render_barcode(code, module=3, height=110):
    bits = ean13_bits(code)
    quiet = 9 * module
    w = len(bits) * module + 2 * quiet
    h = height + 36
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    for i, b in enumerate(bits):
        if b == "1":
            x = quiet + i * module
            d.rectangle([x, 10, x + module - 1, 10 + height], fill=0)
    try:
        f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 16)
    except Exception:
        f = ImageFont.load_default()
    d.text((quiet - 2, 10 + height + 6), code[0] + " " + code[1:7] + " " + code[7:], fill=0, font=f)
    return np.array(img)

def make_scene(code, W=640, Hh=480):
    """Barcode label placed (rotated / perspective) on a textured package-like background."""
    bc = render_barcode(code, module=rng.choice([3, 4]))
    bh, bw = bc.shape
    # background colour + texture
    base = rng.integers(90, 235, size=3).astype(np.float32)
    bg = np.ones((Hh, W, 3), np.float32) * base
    noise = cv2.GaussianBlur(rng.normal(0, 1, (Hh, W)).astype(np.float32), (0, 0), rng.uniform(2, 8))
    bg += noise[..., None] * rng.uniform(8, 25)
    # some printed text blocks on package
    for _ in range(rng.integers(3, 9)):
        x0, y0 = rng.integers(0, W - 80), rng.integers(0, Hh - 20)
        bg[y0:y0 + rng.integers(4, 12), x0:x0 + rng.integers(40, 200)] *= rng.uniform(0.35, 0.7)
    bg = np.clip(bg, 0, 255)
    # white label patch with barcode, scaled to fit
    scale = rng.uniform(0.75, 1.15) * min(W * 0.62 / bw, Hh * 0.55 / bh)
    bc3 = cv2.cvtColor(bc, cv2.COLOR_GRAY2BGR).astype(np.float32)
    bc3 = cv2.resize(bc3, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h2, w2 = bc3.shape[:2]
    pad = 14
    label = np.ones((h2 + 2 * pad, w2 + 2 * pad, 3), np.float32) * 250
    label[pad:pad + h2, pad:pad + w2] = bc3
    lh, lw = label.shape[:2]
    # random rotation + mild perspective
    ang = rng.uniform(-18, 18)
    cx, cy = rng.uniform(0.38, 0.62) * W, rng.uniform(0.4, 0.6) * Hh
    src = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
    jit = rng.uniform(-0.04, 0.04, (4, 2)) * np.array([lw, lh])
    c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    dst = []
    for (x, y), j in zip(src, jit):
        xr, yr = (x - lw / 2) + j[0], (y - lh / 2) + j[1]
        dst.append([cx + c * xr - s * yr, cy + s * xr + c * yr])
    M = cv2.getPerspectiveTransform(src, np.float32(dst))
    warped = cv2.warpPerspective(label, M, (W, Hh), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones((lh, lw), np.float32), M, (W, Hh), flags=cv2.INTER_LINEAR)[..., None]
    return np.clip(bg * (1 - mask) + warped * mask, 0, 255).astype(np.uint8)

def illumination_map(W, Hh, strength):
    """Side-light gradient + vignette, normalised to [1-strength, 1]."""
    ang = rng.uniform(0, 2 * math.pi)
    xs, ys = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, Hh))
    grad = (xs * math.cos(ang) + ys * math.sin(ang) + 1) / 2
    vig = 1 - 0.35 * (xs ** 2 + ys ** 2) / 2
    m = (1 - strength) + strength * grad
    return (m * vig)[..., None].astype(np.float32)

def low_light(img, level):
    """level in (0,1): fraction of normal illuminance. Physically motivated Poisson-Gaussian model."""
    H, W = img.shape[:2]
    lin = (img.astype(np.float32) / 255.0) ** 2.2             # to linear light
    illum = illumination_map(W, H, strength=rng.uniform(0.3, 0.8))
    lin = lin * level * illum
    full_well = rng.uniform(200, 800)                           # photons at saturation (low -> noisier)
    photons = rng.poisson(lin * full_well).astype(np.float32)
    read_sigma = rng.uniform(1.0, 4.0)
    sig = photons + rng.normal(0, read_sigma, lin.shape).astype(np.float32)
    # slight colour cast typical of dim tungsten light
    sig *= np.array([0.9, 1.0, 1.1], np.float32)[None, None, :] if rng.random() < 0.5 else 1.0
    gain = 1.0 / full_well * rng.uniform(1.5, 4.0)             # modest camera gain
    out = np.clip(sig * gain, 0, 1) ** (1 / 2.2)
    return (out * 255).astype(np.uint8), full_well, read_sigma

def decodes(img, code):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    res = pyzbar.decode(g, symbols=[pyzbar.ZBarSymbol.EAN13])
    return any(r.data.decode() == code for r in res)

rows = []
levels = np.concatenate([rng.uniform(0.01, 0.04, 34), rng.uniform(0.04, 0.10, 33), rng.uniform(0.10, 0.25, 33)])
rng.shuffle(levels)
seen = set()
for i in range(100):
    while True:
        d12 = "".join(str(x) for x in rng.integers(0, 10, 12)); code = d12 + checksum(d12)
        if code not in seen: seen.add(code); break
    clean = make_scene(code)
    dark, fw, rs = low_light(clean, float(levels[i]))
    name = f"lowlight_{i+1:03d}.png"
    cv2.imwrite(f"{OUT}/images/{name}", dark)
    cv2.imwrite(f"{OUT}/clean/{name.replace('lowlight','clean')}", clean)
    sev = "strong" if levels[i] < 0.04 else ("medium" if levels[i] < 0.10 else "mild")
    rows.append([name, code, f"{levels[i]:.4f}", sev, f"{fw:.0f}", f"{rs:.2f}", int(decodes(clean, code)), int(decodes(dark, code))])

with open(f"{OUT}/labels.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "ean13", "light_level", "severity", "full_well_photons", "read_noise_sigma", "clean_decodes", "dark_decodes_pyzbar"])
    w.writerows(rows)
n = len(rows)
print("clean decode:", sum(r[6] for r in rows), "/", n, "| dark decode (no processing):", sum(r[7] for r in rows), "/", n)
for s in ["mild", "medium", "strong"]:
    sub = [r for r in rows if r[3] == s]
    print(s, len(sub), "dark decodes:", sum(r[7] for r in sub))
