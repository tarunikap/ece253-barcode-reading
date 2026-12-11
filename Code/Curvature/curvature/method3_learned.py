# Method 3: learned estimator (ML)
#
# Same unwarp as method 1, but instead of trying 37 guesses for (R, c) a model predicts them.
# The model (gradient boosted trees) looks at how the bar spacing changes across the code
# (bars bunch up near the edges of a can) and predicts the view angle on the cylinder at the
# first bar (phi_a) and at the last bar (phi_b). From  x = c + R*sin(phi)  at those two columns:
#     R = (xb - xa) / (sin(phi_b) - sin(phi_a)),   c = xa - R*sin(phi_a)
# It is trained only on synthetic barcodes (see synthetic.py / scripts/train_method3.py).
import pickle
import cv2
import numpy as np
from .preprocess import to_gray, read_barcode, try_read, cleanup_versions, resize_to_width, flatten_shading, rotate_upright
from .method1_cylinder import unwarp

N_PROF = 128   # length of the downsampled brightness profile
N_WIN = 24     # windows for edge density
N_SPACING = 30 # windows for bar spacing


def bar_rows_profile(img):
    # average the rows that actually contain bars (strong left-right edges) -> 1D profile
    h, w = img.shape
    f = img.astype(np.float32)
    e = np.abs(np.diff(f, axis=1)).mean(1)
    e = cv2.blur(e[None, :], (max(3, h // 20), 1))[0]
    rows = e > 0.6 * e.max()
    if rows.sum() >= 4:
        band = f[rows]
    else:
        band = f[int(0.15 * h):int(0.65 * h)]
    return band.mean(0)


def profile_features(img):
    # coarse profile + edge density + edge strength per window + where the code starts/ends
    p = bar_rows_profile(img)

    prof = cv2.resize(p[None, :], (N_PROF, 1), interpolation=cv2.INTER_AREA)[0]
    prof = (prof - prof.mean()) / (prof.std() + 1e-6)

    hp = p - cv2.blur(p[None, :], (31, 1))[0]
    sign = np.sign(hp)
    sign[sign == 0] = 1
    crossings = (np.abs(np.diff(sign)) > 0).astype(np.float32)
    grad = np.abs(np.diff(cv2.GaussianBlur(p[None, :], (5, 1), 0)[0]))

    windows = np.array_split(np.arange(len(crossings)), N_WIN)
    density = np.array([crossings[i].sum() for i in windows])
    if (density > 0).any():
        density = density / (np.median(density[density > 0]) + 1e-6)
    strength = np.array([grad[i].mean() for i in windows])
    strength = strength / (strength.max() + 1e-6)

    strong = np.flatnonzero(grad > 0.3 * grad.max())
    if len(strong):
        ends = np.array([strong[0], strong[-1]]) / len(grad)
    else:
        ends = np.array([0.0, 1.0])
    return np.r_[prof, density, strength, ends].astype(np.float32)


def spacing_features(p):
    # p: bar-row profile resampled to 600 samples.
    # find the bar edges and measure the gap between neighbouring edges in 30 windows.
    # on a can the gaps get smaller toward the edges (by cos of the view angle)
    p = p.astype(np.float32)
    ps = cv2.GaussianBlur(p[None, :], (0, 0), 1.0)[0]
    hp = ps - cv2.blur(ps[None, :], (25, 1))[0]
    g = np.abs(np.diff(ps))
    thr = 0.15 * np.percentile(g, 99)
    sign = np.sign(hp)
    sign[sign == 0] = 1
    idx = np.flatnonzero(np.diff(sign) != 0)
    idx = idx[g[np.clip(idx, 0, len(g) - 1)] > thr]  # keep real edges only
    if len(idx) < 10:
        return np.zeros(4 * N_SPACING + 4, np.float32)

    gaps = np.diff(idx).astype(np.float32)
    mids = (idx[1:] + idx[:-1]) / 2
    typical = np.median(gaps)
    edges = np.linspace(idx[0], idx[-1], N_SPACING + 1)
    q25, q50, count = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        inside = (mids >= a) & (mids < b)
        gg = gaps[inside]
        q25.append(np.percentile(gg, 25) / typical if len(gg) else 0)
        q50.append(np.median(gg) / typical if len(gg) else 0)
        count.append(inside.sum())
    count = np.array(count, np.float32)
    count /= (count.mean() + 1e-6)
    strength = np.array([g[int(a):max(int(a) + 1, int(b))].mean() for a, b in zip(edges[:-1], edges[1:])])
    strength /= (strength.max() + 1e-6)
    # last 4: first edge, last edge, code width, typical gap  (first/last edge = xa, xb)
    ends = [idx[0] / len(p), idx[-1] / len(p), (idx[-1] - idx[0]) / len(p), typical / len(p) * 100]
    return np.r_[q25, q50, count, strength, ends].astype(np.float32)


def all_features(img):
    p = cv2.resize(bar_rows_profile(img)[None, :], (600, 1), interpolation=cv2.INTER_AREA)[0]
    sp = spacing_features(p)
    return np.r_[sp, profile_features(img)].astype(np.float32), sp


def angles_from_truth(k, c, sp):
    # training labels: true view angle (deg) at the first and last bar.
    # k = w/R and c = axis/w come from the synthetic generator, sp = spacing features
    xa, xb = sp[:, -4], sp[:, -3]
    sa = np.clip((xa - c) * k, -1, 1)
    sb = np.clip((xb - c) * k, -1, 1)
    angles = np.degrees(np.c_[np.arcsin(sa), np.arcsin(sb)])
    angles[k < 1e-6] = 0  # flat label
    return angles


def angles_to_R_c(phi_a, phi_b, xa, xb):
    sa, sb = np.sin(np.radians(phi_a)), np.sin(np.radians(phi_b))
    if sb - sa < 0.05 or xb - xa < 0.05:  # almost flat, or not enough code visible
        return None
    R = (xb - xa) / (sb - sa)
    c = xa - R * sa
    return R, c


class CurvatureModel:
    def __init__(self, path=None):
        self.models = None
        if path:
            with open(path, "rb") as f:
                self.models = pickle.load(f)

    def fit(self, X, angles):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.models = []
        for i in range(2):  # one regressor for phi_a, one for phi_b
            m = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.06, max_leaf_nodes=48,
                                              l2_regularization=1.0, random_state=0)
            self.models.append(m.fit(X, angles[:, i]))
        return self

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.models, f)

    def predict(self, img):
        x, sp = all_features(img)
        phi_a = float(self.models[0].predict(x[None])[0])
        phi_b = float(self.models[1].predict(x[None])[0])
        return phi_a, phi_b, float(sp[-4]), float(sp[-3])


def method3(crop, model, refine=True):
    # for each cleanup version: predict once, unwarp once, read.
    # refine=True also tries 4 small changes of the prediction (still way fewer tries than method 1)
    gray = to_gray(crop)
    codes = read_barcode(gray)
    if codes:
        return codes, gray, None

    last = gray
    for setting, img in cleanup_versions(gray):
        codes = try_read(img)
        if codes:
            return codes, img, setting + (None, None)

        small = resize_to_width(img, 600)
        phi_a, phi_b, xa, xb = model.predict(small if setting[2] else flatten_shading(small))
        tries = [(phi_a, phi_b)]
        if refine:
            tries += [(phi_a * 0.85, phi_b * 0.85), (phi_a * 1.15, phi_b * 1.15),
                      (phi_a - 6, phi_b - 6), (phi_a + 6, phi_b + 6)]
        for a, b in tries:
            rc = angles_to_R_c(np.clip(a, -89, 89), np.clip(b, -89, 89), xa, xb)
            if rc is None:
                continue
            R, c = rc
            R = max(R, abs(c) + 0.01, abs(1 - c) + 0.01)  # the whole crop has to be on the can
            out = unwarp(img, R, c)
            last = out
            codes = try_read(out)
            if codes:
                return codes, out, setting + (round(1 / R, 2), round(c, 2))
    return [], last, None


def upright_for_training(img):
    # what the model sees during training: bars vertical, width 600, shading flattened
    return flatten_shading(resize_to_width(rotate_upright(img), 600))
