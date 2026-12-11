# Third-party code and models

The notebooks clone these repositories at run time and import their files unmodified. Their code and weights are **not** copied into this repository.

| Component | Source | Notes |
|---|---|---|
| Retinex (MSRCR, config.json) | https://github.com/dongb5/Retinex | No licence file was found when we checked|
| Zero-DCE++ (model.py, pre-trained weights) | https://github.com/Li-Chongyi/Zero-DCE_extension | Academic research use, CC BY-NC 4.0. |
| Barcode detector and decoder (YOLOv5 model, pyzbar usage) | https://github.com/Tyan-Ng/Webcam-Barcode-Scanner | Baseline scanner used for every experiment. |
| YOLOv5 | https://github.com/ultralytics/yolov5 | Loaded through `torch.hub`. |
| NAFNet | https://github.com/megvii-research/NAFNet | Starting weights for fine-tuning (GoPro). |
| NLM denoising | OpenCV `fastNlMeansDenoisingColored` | Library call. |

## References

- D. J. Jobson, Z. Rahman, G. A. Woodell, "A multiscale Retinex for bridging the gap between color images and the human observation of scenes," IEEE TIP, 1997.
- C. Li, C. Guo, C. C. Loy, "Learning to enhance low-light image via zero-reference deep curve estimation," IEEE TPAMI, 2022.
- L. Chen, X. Chu, X. Zhang, J. Sun, "Simple baselines for image restoration," ECCV 2022.
- A. Buades, B. Coll, J.-M. Morel, "A non-local algorithm for image denoising," CVPR 2005.
