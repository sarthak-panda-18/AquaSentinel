# AquaSentinel ML 2.0 — Model Evaluation Report (`MODEL_EVALUATION_REPORT.md`)

## Baseline Model Benchmarks (Measured on CPU)

| Model | File | Size (MB) | Mean CPU Latency (ms) | P95 CPU Latency (ms) |
| :--- | :--- | :--- | :--- | :--- |
| `MobileNetV3-Small` (Binary Verifier) | `dataset/aquasentinel_final.onnx` | 6.09 | 1.29 | 1.52 |
| `MobileNetV3` (Embedding Extractor) | `docs/aquasentinel_mobilenetv3.onnx` | 3.79 | 2.69 | 3.00 |

## Baseline Behavior on Repository Samples (`backend/uploads/`)

- Total files inspected: `26`
- Corrupted/placeholder 3-byte files: `19` (now rejected at Stage 0 with `CORRUPTED` / `IMAGE_QUALITY_ISSUE`)
- Valid images: `7` (unlabeled; `3` scored `>= 0.60`, `2` scored `0.40–0.60`, `2` scored `< 0.40`)

## Automated Pipeline Verification Results

1. **Python ML Service Tests (`python -m unittest discover -s ml-service/tests -v`):**
   - `4/4` tests passed (`test_health_and_version_endpoints`, `test_preprocessing_equivalence_training_vs_inference`, `test_quality_gate_blurry_dark_blank_corrupted_unsupported_oversized`, `test_unrelated_and_embed_endpoints_on_repo_assets`).
2. **Backend Java Tests (`.\mvnw.cmd test`):**
   - `59/59` tests passed (`0` failures, `0` skipped), including `OnnxLeakMlServiceTest` and `MlControllerTest`.
3. **Frontend Production Build (`npm run build`):**
   - Passed (`147` modules transformed).

## Multi-Class Model Training Status

- **Status:** Pending labeled dataset (`ml-training/data/annotations/dataset_annotations.csv` currently has `0` rows).
- **No fabricated metrics:** Accuracy, macro-F1, PR-AUC, and ECE for `MobileNetV3-Large` and `EfficientNet-B0` will be populated by `ml-training/scripts/evaluate.py` once labeled data is provided.
