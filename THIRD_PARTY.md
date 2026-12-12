# Third-party code and models

Our own code is in `Code/`. The projects below are cloned or downloaded at run time and used unmodified; their code and weights are not copied into this repository, and each keeps its own license.

| Component | Source | Used for | Notes |
|---|---|---|---|
| Webcam-Barcode-Scanner (YOLOv5 barcode model, pyzbar usage) | https://github.com/Tyan-Ng/Webcam-Barcode-Scanner | Baseline detector + decoder for every part | |
| YOLOv5 | https://github.com/ultralytics/yolov5 | Barcode detection | AGPL-3.0, loaded through `torch.hub` |
| ZBar / pyzbar | https://github.com/NaturalHistoryMuseum/pyzbar | Barcode decoding | MIT (pyzbar), LGPL (ZBar) |
| NAFNet | https://github.com/megvii-research/NAFNet | Motion blur, starting weights (GoPro) for fine-tuning | MIT |
| Zero-DCE++ | https://github.com/Li-Chongyi/Zero-DCE_extension | Low light | CC BY-NC 4.0, academic use |
| Retinex (MSRCR) | https://github.com/dongb5/Retinex | Low light | No license file found when we checked |
| NLM denoising | OpenCV `fastNlMeansDenoisingColored` | Low light | Library call |
| scikit-learn | https://scikit-learn.org | Curvature, gradient-boosted trees for the learned estimator | BSD-3 |
