# Run cleanup-only, M1, M2, M3 on the synthetic test set and print decode rate per wrap angle.
#
#   python scripts/make_synthetic_testset.py   (once)
#   python scripts/run_synthetic.py
import os, sys, csv, time
from multiprocessing import Pool
from collections import defaultdict
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curvature.preprocess import cleanup_only
from curvature.method1_cylinder import method1
from curvature.method2_tps import method2
from curvature.method3_learned import method3, CurvatureModel

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "synthetic")
MODEL = CurvatureModel(os.path.join(ROOT, "models", "method3.pkl"))
METHODS = ["cleanup", "M1", "M2", "M3"]


def run_one(row):
    img = cv2.imread(os.path.join(DATA, row["file"]), cv2.IMREAD_GRAYSCALE)
    runs = {"cleanup": lambda: cleanup_only(img)[0], "M1": lambda: method1(img)[0],
            "M2": lambda: method2(img)[0], "M3": lambda: method3(img, MODEL)[0]}
    out = {"file": row["file"], "wrap_deg": row["wrap_deg"], "tilt": row["tilt"]}
    for m in METHODS:
        t0 = time.time()
        out[m] = int(row["digits"] in runs[m]())
        out[m + "_time"] = round(time.time() - t0, 2)
    return out


if __name__ == "__main__":
    with open(os.path.join(DATA, "labels.csv")) as f:
        rows = list(csv.DictReader(f))
    with Pool(2) as p:
        results = p.map(run_one, rows, chunksize=4)

    with open(os.path.join(ROOT, "results", "synthetic_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    by_wrap = defaultdict(list)
    for r in results:
        by_wrap[int(r["wrap_deg"])].append(r)
    print(f"{'wrap':>6s} " + " ".join(f"{m:>8s}" for m in METHODS))
    for wrap in sorted(by_wrap):
        rs = by_wrap[wrap]
        print(f"{wrap:5d}° " + " ".join(f"{100 * sum(r[m] for r in rs) / len(rs):7.0f}%" for m in METHODS))
    print("  all  " + " ".join(f"{100 * sum(r[m] for r in results) / len(results):7.0f}%" for m in METHODS))
    print("time   " + " ".join(f"{sum(r[m + '_time'] for r in results) / len(results):7.2f}s" for m in METHODS))
