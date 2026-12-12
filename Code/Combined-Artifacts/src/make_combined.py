import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
"""
Synthetic combined-artifact barcode images: curvature + motion blur + low light.

For every code and severity level we save five versions of the SAME scene:
  clean, curve (only), blur (only), dark (only), combined (all three)
so each correction can be tested alone and in any order, with known ground truth.

Image formation follows the physics order:
  label wrapped on a cylinder -> projected by the camera (curvature)
  -> camera motion during exposure (blur)
  -> little light reaching the sensor: low signal, shot + read noise, gain, 8-bit, JPEG (low light)
"""
import csv, os, sys, cv2, numpy as np
import barcode

OUT = sys.argv[1] if len(sys.argv) > 1 else ROOT + '/data/combined_synth'
CODES = [l.split(',')[2] for l in open(ROOT + '/data/codes_15.csv').read().split('\n')[1:] if l]
HR = 8                      # render at 8 px/module
PPM = 4.0                   # final px/module at label centre (matches the real crops)
LEVELS = {                  # severity:  half wrap angle (deg), blur (modules), light fraction, read noise
    'mild':   dict(half_wrap=40, blur=1.5, light=0.30, read=0.010),
    'medium': dict(half_wrap=55, blur=2.5, light=0.15, read=0.015),
    'strong': dict(half_wrap=70, blur=3.5, light=0.08, read=0.020),
}

def bits(code):
    return np.array([int(b) for b in barcode.get('ean13', code[:12]).build()[0]])

def label_flat(code, h_mod=60):
    row = np.concatenate([np.zeros(11), bits(code), np.zeros(11)])
    row = np.repeat(row, HR)
    lab = 1.0 - np.tile(row, (h_mod * HR, 1)) * 0.92          # ink is not perfectly black
    return lab.astype(np.float32)

def wrap_cylinder(lab, half_wrap_deg, rng, shade=True):
    """Label (width W) wrapped on a cylinder whose axis is parallel to the bars.
    Projected x = R sin(s/R); label centred, R from the wrap angle. Lambertian shading ~ cos."""
    H, W = lab.shape
    th = np.deg2rad(half_wrap_deg)
    R = (W / 2) / th
    xmax = R * np.sin(th)
    out_w = int(2 * xmax)
    x = np.arange(out_w) - out_w / 2
    s = R * np.arcsin(np.clip(x / R, -1, 1))                   # arc length for each image column
    map_x = np.tile((s + W / 2).astype(np.float32), (H, 1))
    map_y = np.tile(np.arange(H, dtype=np.float32)[:, None], (1, out_w))
    img = cv2.remap(lab, map_x, map_y, cv2.INTER_LINEAR, borderValue=1.0)
    if shade:
        img = img * (0.55 + 0.45 * np.cos(s / R))[None, :]
    return img

def place(img, pad_frac=0.25, bg=0.35):
    """Put the label strip on a darker background (bottle/table) with margin."""
    H, W = img.shape
    ph, pw = int(H * pad_frac), int(W * 0.18)
    return np.pad(img, ((ph, ph), (pw, pw)), constant_values=bg)

def downscale(img):
    return cv2.resize(img, None, fx=PPM / HR, fy=PPM / HR, interpolation=cv2.INTER_AREA)

def motion_blur(img, L_mod, rng):
    L = max(L_mod * PPM, 1.0)
    n = int(np.ceil(L)) + 2
    k = np.zeros((n, n), np.float32); c = (n - 1) / 2
    for t in np.linspace(-L / 2, L / 2, int(L * 6) + 2):
        x = c + t; x0 = int(np.floor(x)); fx = x - x0
        k[int(c), x0] += 1 - fx
        if x0 + 1 < n: k[int(c), x0 + 1] += fx
    k /= k.sum()
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)

def low_light(img, light, read, rng, full_well=600.0):
    """Scene radiance scaled by `light`, Poisson shot noise, Gaussian read noise,
    then the camera applies gain to bring the brightest part back to ~0.45, 8-bit + JPEG."""
    photons = img * light * full_well
    noisy = rng.poisson(np.maximum(photons, 0)) / full_well
    noisy = noisy + rng.normal(0, read, img.shape)
    gain = 0.45 / max(light, 1e-3)                              # auto gain: brightest part ends near 0.45
    return np.clip(noisy * gain, 0, 1)

def to_u8(img, q=None):
    u = (np.clip(img, 0, 1) * 255).round().astype(np.uint8)
    if q: u = cv2.imdecode(cv2.imencode('.jpg', u, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0)
    return u

def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    for lev, p in LEVELS.items():
        for i, code in enumerate(CODES):
            r = np.random.default_rng(1000 * list(LEVELS).index(lev) + i)
            flat = label_flat(code)
            curved_hr = place(wrap_cylinder(flat, p['half_wrap'], r))
            flat_hr = place(flat)
            clean = downscale(flat_hr)
            curve = downscale(curved_hr)
            blur = motion_blur(clean, p['blur'], r)
            dark = low_light(clean, p['light'], p['read'], r)
            comb = low_light(motion_blur(curve, p['blur'], r), p['light'], p['read'], r)
            base = f'{lev}_code{i+1:02d}'
            for kind, im, q in (('clean', clean, None), ('curve', curve, 92), ('blur', blur, 92),
                                ('dark', dark, 85), ('combined', comb, 85)):
                fn = f'{base}_{kind}.png'
                cv2.imwrite(os.path.join(OUT, fn), to_u8(im, q))
                rows.append([fn, kind, lev, code, p['half_wrap'], p['blur'], p['light'], p['read'], PPM])
    with open(os.path.join(OUT, 'labels.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'version', 'severity', 'true_string', 'half_wrap_deg', 'blur_modules',
                    'light_fraction', 'read_noise', 'px_per_module_centre'])
        w.writerows(rows)
    print(len(rows), 'images ->', OUT)

if __name__ == '__main__':
    main()
