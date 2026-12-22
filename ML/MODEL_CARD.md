# AquaSentinel ML 2.0 — Model Card (`MODEL_CARD.md`)

## Model Details

- **Active Baseline Model:** `aquasentinel-mobilenetv3-binary-v2` (`MobileNetV3-Small`, `dataset/aquasentinel_final.onnx`, 6.09 MB)
- **Embedding Model:** `aquasentinel-mobilenetv3-oneclass-v1` (`MobileNetV3`, `docs/aquasentinel_mobilenetv3.onnx`, 3.79 MB, 576-dim)
- **Target ML 2.0 Models:** Two-stage hierarchical `MobileNetV3-Large` / `EfficientNet-B0` (`ml-training/` pipeline ready; awaiting labeled dataset)

## Intended Use

- Pre-submission screening and coordinator triage support for citizen-uploaded water infrastructure issue photographs (`JPEG`, `PNG`, `WEBP` up to 5 MB).
- **Human-in-the-loop:** Predictions never auto-approve real-world incidents when `manualReviewRequired` is `true`; coordinators retain full override authority.

## Limitations

- The active baseline model (`aquasentinel_final.onnx`) is binary (`POSITIVE` / `NEGATIVE`) and cannot distinguish all 7 specific water problem sub-categories until the Stage 2 multi-class model is trained on labeled data.
- Image quality thresholds (blur, darkness, overexposure, contrast) are heuristic gates designed to catch unusable uploads before inference.
- Webcam/live camera capture is intentionally excluded in this release.
