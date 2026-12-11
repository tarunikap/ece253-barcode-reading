# Train method 3 from scratch on synthetic curved barcodes.
# Takes about 5 minutes on 2 CPU cores for 24000 images.
#
#   python scripts/train_method3.py            (24000 images, saves models/method3.pkl)
#   python scripts/train_method3.py 5000       (smaller, quicker test)
import os, sys, time
from multiprocessing import Pool
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from curvature.synthetic import training_image
from curvature.method3_learned import (upright_for_training, profile_features, spacing_features,
                                       bar_rows_profile, angles_from_truth, CurvatureModel)

ROOT = os.path.join(os.path.dirname(__file__), "..")


def one_sample(seed):
    img, k, c = training_image(seed)
    u = upright_for_training(img)
    p = cv2.resize(bar_rows_profile(u)[None, :], (600, 1), interpolation=cv2.INTER_AREA)[0]
    sp = spacing_features(p)
    return np.r_[sp, profile_features(u)], sp, k, c


def build(n, first_seed):
    with Pool(2) as pool:
        out = pool.map(one_sample, range(first_seed, first_seed + n), chunksize=64)
    X = np.stack([o[0] for o in out])
    SP = np.stack([o[1] for o in out])
    k = np.array([o[2] for o in out])
    c = np.array([o[3] for o in out])
    return X, angles_from_truth(k, c, SP)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24000
    t0 = time.time()
    X, A = build(n, 0)
    Xv, Av = build(2000, 10_000_000)  # separate validation images (different seeds)
    print(f"made {n} training + 2000 validation images in {time.time() - t0:.0f} s")

    model = CurvatureModel().fit(X, A)
    pred = np.c_[model.models[0].predict(Xv), model.models[1].predict(Xv)]
    err = np.abs(pred - Av)
    print(f"validation error of the angles: mean {err.mean():.1f} deg, median {np.median(err):.1f} deg")

    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    model.save(os.path.join(ROOT, "models", "method3.pkl"))
    print("saved models/method3.pkl")
