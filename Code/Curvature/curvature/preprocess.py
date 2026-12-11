# Shared helpers: reading the barcode and cleaning up the YOLO crop.
import cv2
import numpy as np
from pyzbar import pyzbar


def read_barcode(gray):
    # same decoder the Webcam-Barcode-Scanner repo uses
    return [d.data.decode(errors="ignore") for d in pyzbar.decode(np.ascontiguousarray(gray, dtype=np.uint8))]


def add_margin(img):
    # zbar needs a white quiet zone around the code, YOLO crops are usually too tight
    m = max(20, img.shape[1] // 8)
    return cv2.copyMakeBorder(img, m // 2, m // 2, m, m, cv2.BORDER_CONSTANT, value=255)


def try_read(img):
    # bars are vertical so squashing the height doesn't lose anything, it just makes zbar faster
    h, w = img.shape
    if h > 240:
        img = cv2.resize(img, (w, 240), interpolation=cv2.INTER_AREA)
    return read_barcode(add_margin(img))


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_to_width(img, width):
    s = width / img.shape[1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=s, fy=s, interpolation=interp)


def rotate_upright(img):
    # structure tensor: theta = 0.5 * atan2(2 Jxy, Jxx - Jyy) is the main gradient direction.
    # for a barcode the gradient is across the bars, so rotating by theta makes the bars vertical
    f = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    angle = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))

    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    # grow the canvas so nothing gets cut off
    c, s = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += new_w / 2 - w / 2
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderValue=255)


def flatten_shading(img):
    # one side of a can is usually darker. stretch every column between its local
    # black level (erode) and local white level (dilate) so both sides get the same contrast
    k = max(15, (img.shape[1] // 15) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    hi = cv2.GaussianBlur(cv2.dilate(img, se).astype(np.float32), (k, 1), 0)
    lo = cv2.GaussianBlur(cv2.erode(img, se).astype(np.float32), (k, 1), 0)
    out = (img.astype(np.float32) - lo) / np.maximum(hi - lo, 10) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def cleanup_versions(gray):
    # all the cleanup variants we try: (rotate or not) x (width 600 or 900) x (flatten or not)
    for rotate in (False, True):
        base = rotate_upright(gray) if rotate else gray
        for width in (600, 900):
            small = resize_to_width(base, width)
            for flat in (False, True):
                img = flatten_shading(small) if flat else small
                yield (rotate, width, flat), img


def cleanup_only(crop):
    # baseline for the comparison: same cleanup as the methods but no unwarp
    gray = to_gray(crop)
    codes = read_barcode(gray)
    if codes:
        return codes, gray, None
    for setting, img in cleanup_versions(gray):
        codes = try_read(img)
        if codes:
            return codes, img, setting
    return [], gray, None
