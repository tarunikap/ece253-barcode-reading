# Method 1: inverse cylinder unwarp (conventional)
#
# A label on a can of radius R seen from the front: the point at arc length s on the
# flat label shows up at  x = c + R*sin(s/R)  (c = column of the can's axis).
# So we go backwards: for every column s of the flat label we look up x and copy that pixel.
# R and c are unknown, so we try a list of guesses and keep the first one that pyzbar
# reads (pyzbar only returns an EAN/UPC if the check digit is correct).
import cv2
import numpy as np
from .preprocess import to_gray, read_barcode, try_read, cleanup_versions

# guesses for R and c, both as a fraction of the crop width.
# R has to be at least as big as the distance from the axis to either side of the crop
GUESSES = [(R, c) for R in (0.55, 0.6, 0.7, 0.8, 1.0, 1.3, 1.7, 2.5)
           for c in np.round(np.linspace(0.2, 0.8, 7), 2)
           if R >= max(c, 1 - c)]


def unwarp(img, R, c):
    h, w = img.shape
    c = c * w
    R = R * w
    # range of s that is visible inside the crop
    s_left = R * np.arcsin(np.clip(-c / R, -1, 1))
    s_right = R * np.arcsin(np.clip((w - 1 - c) / R, -1, 1))
    n = max(2, int(s_right - s_left))
    s = np.linspace(s_left, s_right, n)
    x = c + R * np.sin(s / R)  # where each flat-label column came from

    map_x = np.tile(x.astype(np.float32), (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, n))
    return cv2.remap(img, map_x, map_y, cv2.INTER_CUBIC, borderValue=255)


def method1(crop):
    gray = to_gray(crop)
    codes = read_barcode(gray)  # first try exactly what the repo does
    if codes:
        return codes, gray, None

    for setting, img in cleanup_versions(gray):
        for R, c in [(None, None)] + GUESSES:  # (None, None) = cleanup only, no unwarp
            out = img if R is None else unwarp(img, R, c)
            codes = try_read(out)
            if codes:
                return codes, out, setting + (R, c)
    return [], gray, None
