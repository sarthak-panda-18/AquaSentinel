# AquaSentinel — ML Dataset Audit (`ML_DATASET_AUDIT.md`)

**Date:** 2026-12-21  
**Scope:** Audit of existing models, preprocessing specifications, current dataset assets, and dataset preparation gaps prior to building the `ml-training/` dataset engineering pipeline.

---

## 1. Existing Model & Dataset Artifacts

| Artifact | Location | Purpose | Input / Output Spec |
| :--- | :--- | :--- | :--- |
| Baseline binary verifier | `dataset/aquasentinel_final.onnx` (6.09 MB) | Binary `NEGATIVE` / `POSITIVE` leak check | `input`: `float32[batch, 3, 224, 224]` NCHW RGB, ImageNet mean/std |
| Baseline config | `dataset/model_config.json` | Verifier metadata & thresholds | `recommended_threshold: 0.6`, `resize_method: bilinear_224x224` |
| Duplicate embedder | `docs/aquasentinel_mobilenetv3.onnx` (3.79 MB) | Visual similarity / OOD centroid | `input_image`: `float32[batch, 224, 224, 3]` NHWC raw `[0, 255]` |
| Stage 1 relevance ONNX | `ml-training/experiments/relevance/relevance.onnx` | 3-class `WATER_PROBLEM` / `NO_WATER_PROBLEM` / `UNRELATED` | `input`: `float32[batch, 3, 224, 224]` NCHW RGB, `letterbox_pad` |
| Stage 2 problem ONNX | `ml-training/experiments/problem/problem.onnx` | 7-class water-problem subtype | `input`: `float32[batch, 3, 224, 224]` NCHW RGB, `letterbox_pad` |
| Initial Wikimedia dataset | `dataset/updatedDataset/` (390 images) | Starter CC/public-domain images across 9 folders | 185 problem, 70 normal water, 135 unrelated |
| Sample citizen uploads | `backend/uploads/` (26 files) | Unlabeled app upload samples (19 are 3-byte placeholders, 7 valid images) | Unlabeled |

All existing ONNX models (`dataset/aquasentinel_final.onnx`, `docs/aquasentinel_mobilenetv3.onnx`, and `ml-training/experiments/`) are preserved untouched.

---

## 2. Existing Preprocessing Requirements

From `dataset/model_config.json`, `ml-service/preprocessing.py`, and `ml-training/scripts/preprocessing.py`:
- **Color space:** RGB (with EXIF orientation applied via `ImageOps.exif_transpose`).
- **Target resolution:** `224 × 224`.
- **Resizing:** `letterbox_pad` (aspect-ratio-preserving resize with `(114, 114, 114)` padding) for ML 2.0 models; `bilinear_224x224` for legacy `aquasentinel_final.onnx`.
- **Normalization:** ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` on `[0, 1]` scaled floats, `NCHW` layout.
- **Embedder exception:** `docs/aquasentinel_mobilenetv3.onnx` requires `NHWC` `[1, 224, 224, 3]` raw `[0, 255]` floats.

---

## 3. Current Upload & Classification Workflow

- **Frontend (`ReportIssuePage.jsx` + `MlImageUpload.jsx`):** Upload-only drag-and-drop and file picker (`JPG/PNG/WEBP`, max 5 MB) calling `POST /api/ml/analyze` prior to issue submission.
- **Backend (`MlController.java` -> `OnnxLeakMlService.java`):** Delegates over HTTP/1.1 to `ml-service` (`http://localhost:8000/analyze`), with in-process ONNX + Java quality gating as fallback.
- **Inference (`ml-service/app.py`):** Runs Stage 0 quality gate, Stage 1 relevance, Stage 2 problem subtype, and `/embed` duplicate vector extraction.

---

## 4. Missing Dataset Engineering Components Identified

1. **Standardized raw/processed/rejected/splits directory layout** under `ml-training/dataset/`.
2. **YAML-driven central configuration** (`ml-training/configs/dataset_config.yaml`) governing formats, dimensions, quality thresholds, duplicate thresholds, splits, and taxonomy.
3. **Standalone validation & quarantine pipeline** (`validate_images.py`) moving corrupted/unsupported/invalid files to `rejected/` while flagging (not deleting) dark/blurry real-world incidents.
4. **Dedicated duplicate & near-duplicate audit** (`remove_duplicates.py`) using SHA-256 + perceptual dHash with configurable similarity thresholds and non-destructive quarantine.
5. **Safe annotation management** (`annotations/labels.csv`, `dataset_sources.csv`, `annotation_guidelines.md`, `generate_annotations.py`) supporting `UNCERTAIN` review state without overwriting existing manual edits.
6. **Stratified, incident-grouped physical/reference splitting** (`split_dataset.py`) into `splits/train`, `splits/validation`, `splits/test`.
7. **Reproducible offline preprocessing** (`preprocess_images.py`) writing `processed/` + manifest.
8. **Statistics, imbalance/leakage warnings, and HTML/JSON reporting** (`dataset_statistics.py`, `generate_dataset_report.py`).
9. **Separate local dataset management web UI** (`ml-training/ui/app.py`) and **comprehensive automated dataset pipeline tests**.

---

## 5. Recommended Dataset Preparation Architecture

```text
dataset/raw/<category>/
  └─> validate_images.py     ──(invalid)──> dataset/rejected/
  └─> remove_duplicates.py   ──(dupes)────> dataset/rejected/duplicates/
  └─> generate_annotations.py ───────────> annotations/labels.csv
  └─> split_dataset.py       ──(70/15/15)─> dataset/splits/{train,validation,test}/
  └─> preprocess_images.py   ──(224x224)──> dataset/processed/
  └─> dataset_statistics.py + generate_dataset_report.py ──> reports/
```
