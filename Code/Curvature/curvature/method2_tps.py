# Method 2: thin-plate spline (TPS) warp (conventional)
#
# Doesn't assume a perfect cylinder. We measure how much the bar pattern is shifted
# left/right at 5 heights (8 segments each) compared to the middle row, fit a TPS through
# those shifts (smoothest warp that matches them), warp so every bar is vertical,
# and then unwarp like method 1.
import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from .preprocess import to_gray, read_barcode, try_read, cleanup_versions
from .method1_cylinder import GUESSES, unwarp


def straighten_bars(img, n_seg=8, bands=(0.15, 0.3, 0.45, 0.6, 0.75)):
    h, w = img.shape
    f = img.astype(np.float32)

    # reference profile: average of a few rows near the middle
    ref_y = int(0.45 * h)
    ref = f[ref_y - 4:ref_y + 5].mean(0)

    points, shifts = [], []
    seg = w // n_seg
    max_shift = seg // 3
    for b in bands:
        y = int(b * h)
        prof = f[max(0, y - 4):y + 5].mean(0)
        for i in range(n_seg):
            a = i * seg
            r0 = ref[a:a + seg] - ref[a:a + seg].mean()
            best_score, best_shift = -1e18, 0
            # normalised cross-correlation over small shifts
            for sh in range(-max_shift, max_shift + 1):
                lo, hi = a + sh, a + sh + seg
                if lo < 0 or hi > w:
                    continue
                p = prof[lo:hi] - prof[lo:hi].mean()
                score = float((p * r0).sum()) / (np.linalg.norm(p) * np.linalg.norm(r0) + 1e-6)
                if score > best_score:
                    best_score, best_shift = score, sh
            if best_score > 0.5:  # only keep matches we trust
                points.append((a + seg / 2, y))
                shifts.append(best_shift)

    if len(shifts) < 6:
        return img

    points = np.array(points, float)
    shifts = np.array(shifts, float)
    # copy the top and bottom band to the image border so the spline doesn't extrapolate wildly
    top = points[:, 1] == points[:, 1].min()
    bot = points[:, 1] == points[:, 1].max()
    points = np.vstack([points,
                        np.c_[points[top, 0], np.zeros(top.sum())],
                        np.c_[points[bot, 0], np.full(bot.sum(), h - 1)]])
    shifts = np.r_[shifts, shifts[top], shifts[bot]]

    tps = RBFInterpolator(points, shifts, kernel="thin_plate_spline", smoothing=5.0)
    # evaluate on a coarse grid and upsample, much faster than every pixel
    gy, gx = np.mgrid[0:h:8, 0:w:8]
    dx = tps(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape).astype(np.float32)
    dx = cv2.resize(dx, (w, h), interpolation=cv2.INTER_LINEAR)
    dx = np.clip(dx, -seg, seg)

    map_x = (np.arange(w, dtype=np.float32)[None, :] + dx).astype(np.float32)
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))
    return cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderValue=255)


def method2(crop):
    gray = to_gray(crop)
    codes = read_barcode(gray)
    if codes:
        return codes, gray, None

    for setting, img in cleanup_versions(gray):
        straight = straighten_bars(img)
        for R, c in [(None, None)] + GUESSES:
            out = straight if R is None else unwarp(straight, R, c)
            codes = try_read(out)
            if codes:
                return codes, out, setting + (R, c)
    return [], gray, None
