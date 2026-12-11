# Run every method on the 22 real photos and save a table.
# Uses the YOLO crops in Dataset/Curvature/Test/real/crops (made with scripts/crop_with_yolo.py).
# A photo with no crop = YOLO didn't find the barcode, counted as a failure.
#
#   python scripts/run_real_photos.py
import os, sys, csv, time
from multiprocessing import Pool
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curvature.preprocess import read_barcode, to_gray, cleanup_only
from curvature.method1_cylinder import method1
from curvature.method2_tps import method2
from curvature.method3_learned import method3, CurvatureModel

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL = CurvatureModel(os.path.join(ROOT, "models", "method3.pkl"))
METHODS = ["repo", "cleanup", "M1", "M2", "M3"]


def correct(codes, truth):
    # pyzbar sometimes adds/drops a leading 0 for UPC-A vs EAN-13
    return any(c == truth or "0" + c == truth or c == "0" + truth for c in codes)


def run_one(row):
    name, truth = row
    path = os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "crops", name + ".png")
    out = {"photo": name, "digits": truth}
    if not os.path.exists(path):
        for m in METHODS:
            out[m], out[m + "_time"], out[m + "_read"] = 0, 0.0, ""
        return out
    crop = cv2.imread(path)
    runs = {"repo": lambda: read_barcode(to_gray(crop)),
            "cleanup": lambda: cleanup_only(crop)[0],
            "M1": lambda: method1(crop)[0],
            "M2": lambda: method2(crop)[0],
            "M3": lambda: method3(crop, MODEL)[0]}
    for m in METHODS:
        t0 = time.time()
        codes = runs[m]()
        out[m + "_time"] = round(time.time() - t0, 2)
        out[m] = int(correct(codes, truth))
        out[m + "_read"] = ";".join(codes)
    return out


if __name__ == "__main__":
    with open(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "labels.csv")) as f:
        rows = [(r["photo"], r["digits"]) for r in csv.DictReader(f)]
    with Pool(2) as p:
        results = p.map(run_one, rows)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "real_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    n = len(results)
    print(f"{'method':10s} {'decoded':>10s} {'wrong':>6s} {'time/photo':>11s}")
    for m in METHODS:
        ok = sum(r[m] for r in results)
        wrong = sum(1 for r in results if r[m + "_read"] and not r[m])
        t = sum(r[m + "_time"] for r in results) / n
        print(f"{m:10s} {ok:4d}/{n} {100 * ok / n:3.0f}% {wrong:6d} {t:9.2f} s")
    fallback = sum(1 for r in results if r["M1"] or r["M3"])
    print(f"M1 with M3 as fallback: {fallback}/{n}")
