# Write the synthetic test set to Dataset/Curvature/Test/synthetic (fixed seeds, so it is always the same images).
# 20 settings x 15 images = 300: wrap 0/45/60/70/80 deg, module 3 or 2 px, with/without camera tilt.
#
#   python scripts/make_synthetic_testset.py
import os, sys, csv
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curvature.synthetic import test_image, TEST_CELLS, PER_CELL

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "Dataset", "Curvature", "Test", "synthetic")
os.makedirs(OUT, exist_ok=True)

rows = []
for ci in range(len(TEST_CELLS)):
    for k in range(PER_CELL):
        code, img, (Rw, cw), (wrap, mpx, lean) = test_image(ci, k)
        name = f"wrap{wrap:02d}_mod{mpx:.0f}px_tilt{int(lean > 0)}_{k:02d}.png"
        cv2.imwrite(os.path.join(OUT, name), img)
        rows.append([name, code, wrap, mpx, lean, "flat" if not np.isfinite(Rw) else round(float(Rw), 4), round(float(cw), 4)])

with open(os.path.join(OUT, "labels.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["file", "digits", "wrap_deg", "module_px", "tilt", "R_over_width", "c_over_width"])
    w.writerows(rows)
print("wrote", len(rows), "images to", OUT)
