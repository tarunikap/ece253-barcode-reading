# Synthetic curved barcodes with known geometry (used to train method 3 and for the 300-image test set).
#
# Steps, in the order they happen in a real camera:
#   1. flat EAN-13 label (bars + digits underneath)
#   2. label wrapped on a can and seen from the front:  x = c + R*sin(s/R), plus cos shading of the curved surface
#   3. optional: camera slightly above (bars lean), glare stripe
#   4. optional: motion blur (box of length L pixels), less light
#   5. sensor noise (Poisson + read noise), 8 bit, optional JPEG
import cv2
import numpy as np

L_CODE = ["0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011", "0110111", "0001011"]
G_CODE = ["0100111", "0110011", "0011011", "0100001", "0011101", "0111001", "0000101", "0010001", "0001001", "0010111"]
R_CODE = ["1110010", "1100110", "1101100", "1000010", "1011100", "1001110", "1010000", "1000100", "1001000", "1110100"]
PARITY = ["LLLLLL", "LLGLGG", "LLGGLG", "LLGGGL", "LGLLGG", "LGGLLG", "LGGGLL", "LGLGLG", "LGLGGL", "LGGLGL"]


def random_ean13(rng):
    d = [int(x) for x in rng.integers(0, 10, 12)]
    s = sum(d[i] * (3 if i % 2 else 1) for i in range(12))
    d.append((10 - s % 10) % 10)  # check digit
    return "".join(map(str, d))


def ean13_modules(code):
    d = [int(ch) for ch in code]
    bits = "101"
    for i, p in enumerate(PARITY[d[0]]):
        bits += (L_CODE if p == "L" else G_CODE)[d[i + 1]]
    bits += "01010"
    for i in range(7, 13):
        bits += R_CODE[d[i]]
    bits += "101"
    return np.array([int(b) for b in bits])  # 95 modules, 1 = black


def draw_label(code, m=8, quiet=11, digits=True):
    # flat label, m pixels per module. bar = 0.08, paper = 0.85 (reflectance)
    mods = np.r_[np.zeros(quiet), ean13_modules(code), np.zeros(quiet)]
    row = np.repeat(np.where(mods > 0, 0.08, 0.85), m)
    label = np.tile(row, (int(0.40 * len(row)), 1)).astype(np.float32)
    if digits:
        txt = np.full((int(12 * m), len(row)), 217, np.uint8)
        x0 = quiet * m
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, m * 0.32, max(1, m // 3)
        cv2.putText(txt, code[0], (int(x0 - 8 * m), int(10 * m)), font, scale, 20, thick, cv2.LINE_AA)
        cv2.putText(txt, code[1:7], (int(x0 + 4 * m), int(10 * m)), font, scale, 20, thick, cv2.LINE_AA)
        cv2.putText(txt, code[7:], (int(x0 + 50 * m), int(10 * m)), font, scale, 20, thick, cv2.LINE_AA)
        label = np.vstack([label, txt.astype(np.float32) / 255.0])
    return label


def wrap_on_can(label, wrap_deg, turn_deg, R_img, margin=0.08, can_tone=0.45, bg_tone=0.25):
    # label covers angles [turn - wrap, turn + wrap] around the can.
    # turn_deg rotates the can so the code doesn't have to face the camera.
    # returns the image and the true R/w and c/w
    h, w_lab = label.shape
    th, p0 = np.radians(wrap_deg), np.radians(turn_deg)
    R_lab = w_lab / (2 * th)  # arc length of the label = its width
    lo, hi = max(p0 - th, np.radians(-88)), min(p0 + th, np.radians(88))
    x_lo, x_hi = np.sin(lo), np.sin(hi)
    span = x_hi - x_lo
    out_w = int(round(R_img * span * (1 + 2 * margin)))
    c = (0 - x_lo + margin * span) * R_img  # column of the can's axis
    scale = R_img / R_lab
    out_h = int(round(h * scale))

    X = np.arange(out_w, dtype=np.float64)
    xr = (X - c) / R_img
    on_can = np.abs(xr) < 1
    phi = np.arcsin(np.clip(xr, -1, 1))
    s = (phi - p0) * R_lab + w_lab / 2  # label column seen at each image column
    on_label = on_can & (np.abs(phi - p0) <= th)

    map_x = np.tile(s.astype(np.float32), (out_h, 1))
    map_y = np.tile((np.arange(out_h) / scale).astype(np.float32)[:, None], (1, out_w))
    lab_img = cv2.remap(label, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    shade = np.where(on_can, 0.35 + 0.65 * np.cos(phi), 1.0)  # light from the camera side
    img = np.where(on_label[None, :], lab_img, np.where(on_can, can_tone, bg_tone)[None, :]) * shade[None, :]
    return img.astype(np.float32), R_img / out_w, c / out_w


def curved_code(code, wrap_deg, module_px, rng, turn=0.0, lean=0.0, digits=True, tones=(0.45, 0.25)):
    # module_px = width of one module (in pixels) where the label faces the camera most
    m = 8
    label = cv2.GaussianBlur(draw_label(code, m=m, digits=digits), (0, 0), 0.25 * m)  # print/lens softness
    w_lab = label.shape[1]
    SS = 4  # draw 4x bigger and shrink, like a camera pixel averaging light
    if wrap_deg < 1:
        sc = module_px / m * SS
        big = cv2.resize(label, (int(w_lab * sc), int(label.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        mg = int(0.08 * big.shape[1])
        big = cv2.copyMakeBorder(big, 0, 0, mg, mg, cv2.BORDER_CONSTANT, value=tones[0])
        Rw, cw = np.inf, 0.5
    else:
        th, p0 = np.radians(wrap_deg), np.radians(turn)
        R_lab = w_lab / (2 * th)
        phis = np.linspace(max(p0 - th, -1.5), min(p0 + th, 1.5), 200)
        R_img = module_px / m * R_lab / np.cos(phis).max() * SS
        big, Rw, cw = wrap_on_can(label, wrap_deg, turn, R_img, can_tone=tones[0], bg_tone=tones[1])
    if lean:  # camera slightly above the can -> perspective, bars lean outwards
        H, W = big.shape
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        d = lean * W / 2
        dst = np.float32([[d, 0], [W - d, 0], [W, H], [0, H]])
        big = cv2.warpPerspective(big, cv2.getPerspectiveTransform(src, dst), (W, H),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.resize(big, (max(8, big.shape[1] // SS), max(8, big.shape[0] // SS)), interpolation=cv2.INTER_AREA)
    return img, (Rw, cw)


def motion_blur(img, L):
    if L <= 1:
        return img
    k = np.ones((1, int(round(L))), np.float32) / round(L)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REPLICATE)


def camera_noise(img, light, rng, full_well=4000.0, read_sigma=3.0):
    photons = img * light * full_well
    e = rng.poisson(np.clip(photons, 0, None)).astype(np.float32) + rng.normal(0, read_sigma, img.shape)
    return np.clip(e / full_well * 255.0, 0, 255).astype(np.uint8)


def add_glare(img, rng, strength):
    h, w = img.shape
    xg, sg = rng.uniform(0.1, 0.9) * w, rng.uniform(0.02, 0.08) * w
    stripe = strength * np.exp(-0.5 * ((np.arange(w) - xg) / sg) ** 2)
    return np.clip(img + stripe[None, :], 0, 1.2).astype(np.float32)


def jpeg(img, q):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def make_image(code, rng, wrap_deg=0, module_px=2.5, L=0, light=1.0, turn=0.0, lean=0.0,
               digits=True, glare=0.0, jpeg_q=None, tones=(0.45, 0.25)):
    img, truth = curved_code(code, wrap_deg, module_px, rng, turn, lean, digits, tones)
    if glare:
        img = add_glare(img, rng, glare)
    img = motion_blur(img, L)
    out = camera_noise(img, light, rng)
    if jpeg_q:
        out = jpeg(out, jpeg_q)
    return out, truth


# ---------- the two datasets ----------

TEST_CELLS = [(w, m, l) for l in (0.0, 0.12) for m in (3.0, 2.0) for w in (0, 45, 60, 70, 80)]
PER_CELL = 15


def test_image(cell_index, k):
    # one image of the synthetic test set (20 cells x 15 = 300; the report uses the 45-80 deg cells)
    wrap, mpx, lean = TEST_CELLS[cell_index]
    rng = np.random.default_rng(1000 * cell_index + k)
    code = random_ean13(rng)
    img, truth = make_image(code, rng, wrap_deg=wrap, module_px=mpx, turn=rng.uniform(-30, 30), lean=lean, jpeg_q=85)
    return code, img, truth, (wrap, mpx, lean)


def training_image(seed):
    # one random training image for method 3 (wide range of everything)
    rng = np.random.default_rng(seed)
    code = random_ean13(rng)
    wrap = 0.0 if rng.random() < 0.12 else rng.uniform(5, 85)
    img, (Rw, cw) = make_image(code, rng, wrap_deg=wrap, module_px=rng.uniform(1.6, 4.0),
                               turn=rng.uniform(-45, 45), lean=rng.choice([0.0, rng.uniform(0, 0.15)]),
                               L=rng.choice([0, 0, rng.uniform(2, 6)]), light=rng.choice([1.0, 1.0, rng.uniform(0.15, 1.0)]),
                               digits=rng.random() < 0.85, glare=rng.choice([0.0, rng.uniform(0.1, 0.6)]),
                               jpeg_q=rng.choice([None, rng.uniform(50, 95)]),
                               tones=(rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.6)))
    # YOLO-like box: randomly cut into the code or leave extra margin
    h, w = img.shape
    a, b = rng.uniform(-0.06, 0.10, 2)
    x0, x1 = int(max(0, -a) * w), w - int(max(0, -b) * w)
    img = img[:, x0:x1]
    if np.isfinite(Rw):
        cw = (cw * w - x0) / (x1 - x0)
        Rw = Rw * w / (x1 - x0)
    w2 = img.shape[1]
    pl, pr = int(max(0, a) * w2), int(max(0, b) * w2)
    img = cv2.copyMakeBorder(img, 0, 0, pl, pr, cv2.BORDER_REPLICATE)
    W = img.shape[1]
    if np.isfinite(Rw):
        cw = (cw * w2 + pl) / W
        Rw = Rw * w2 / W
    if rng.random() < 0.5:  # mirror left-right
        img = img[:, ::-1].copy()
        cw = 1 - cw
    if rng.random() < 0.3:  # upside down
        img = img[::-1].copy()
    k = 0.0 if not np.isfinite(Rw) else 1.0 / Rw
    c = cw if np.isfinite(Rw) else 0.5
    return img, k, c
