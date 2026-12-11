# Crop the barcode out of each photo with the YOLOv5 model from Webcam-Barcode-Scanner
# (same as the original repo: highest-confidence box, no changes).
# Needs torch + the scanner repo cloned next to this one. Easiest in Colab.
#
#   git clone https://github.com/Tyan-Ng/Webcam-Barcode-Scanner.git
#   python scripts/crop_with_yolo.py ../Webcam-Barcode-Scanner/model.pt
import os, sys, csv
import cv2
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
weights = sys.argv[1] if len(sys.argv) > 1 else "Webcam-Barcode-Scanner/model.pt"
model = torch.hub.load("ultralytics/yolov5", "custom", path=weights, trust_repo=True)

with open(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "labels.csv")) as f:
    names = [r["photo"] for r in csv.DictReader(f)]

os.makedirs(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "crops"), exist_ok=True)
for name in names:
    frame = cv2.imread(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "photos", name + ".jpg"))
    det = model(frame).pandas().xyxy[0]
    if len(det) == 0:
        print(name, "-> YOLO found nothing")
        continue
    d = det.iloc[det["confidence"].argmax()]
    x1, y1, x2, y2 = map(int, (d.xmin, d.ymin, d.xmax, d.ymax))
    cv2.imwrite(os.path.join(ROOT, "..", "..", "Dataset", "Curvature", "Test", "real", "crops", name + ".png"), frame[y1:y2, x1:x2])
    print(name, "-> cropped")
