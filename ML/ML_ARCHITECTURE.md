# AquaSentinel ML 2.0 — Architecture (`ML_ARCHITECTURE.md`)

## Overview

AquaSentinel ML 2.0 implements a hierarchical, CPU-friendly water problem recognition and verification pipeline integrated across three layers:

1. **Inference Service (`ml-service/` — FastAPI + ONNX Runtime CPU)**
   - **Stage 0 (Validation & Quality Gate):** `ml-service/preprocessing.py` enforces max size (5 MB), allowed formats (`JPEG`, `PNG`, `WEBP`), minimum resolution (`64x64`), EXIF orientation correction, RGB conversion, and objective quality checks (blur via 3x3 Laplacian variance, darkness, overexposure, low contrast).
   - **Stage 1 (Relevance & OOD Gate):** Separates `WATER_PROBLEM`, `NO_WATER_PROBLEM`, and `UNRELATED` using calibrated probabilities and MobileNetV3 embedding centroid similarity (`docs/aquasentinel_mobilenetv3.onnx`).
   - **Stage 2 (Problem Classification):** Classifies water problems into the configurable taxonomy (`PIPELINE_LEAKAGE`, `TAP_FAUCET_LEAKAGE`, `TANK_LEAKAGE_OVERFLOW`, `WATERLOGGING_FLOODING`, `DRAINAGE_SEWAGE_OVERFLOW`, `WATER_WASTAGE`, `INFRASTRUCTURE_DAMAGE`, `NO_WATER_PROBLEM`, `UNRELATED`, `UNCERTAIN`).
   - **Visual Duplicate Embeddings:** `/embed` uses NHWC `[1, 224, 224, 3]` raw `[0, 255]` tensors matching `docs/aquasentinel_mobilenetv3.onnx` (`576`-dim normalized vector).

2. **Backend Integration (`backend/` — Spring Boot 3.4.5)**
   - `OnnxLeakMlService` is the single authoritative analyzer: when `app.ml.service-url` (`http://localhost:8000`) is configured and reachable, it delegates `/analyze` to `ml-service`, and falls back to identical in-process ONNX Runtime + Java quality gating if `ml-service` is offline.
   - `MlController` exposes `GET /api/ml/model-info` and `POST /api/ml/verify-leakage` (aliased to `/api/ml/analyze`).
   - `WaterIssue` persists `mlVerificationStatus`, `mlLeakProbability`, `mlManualReviewRequired`, `mlModelVersion`, `mlProblemType`, `mlConfidence`, `mlQualityStatus`, `mlReason`, `mlPredictedAt`, and `mlEmbedding`.
   - `AutomatedWorkflowService` never auto-approves incidents solely from ML when `manualReviewRequired` is `true`, preserving coordinator review and override authority.

3. **Frontend Integration (`frontend/` — React 19 + Vite)**
   - `MlImageUpload.jsx` in `ReportIssuePage.jsx` provides **upload-only** (no webcam/camera capture) drag-and-drop and file selection, preview, upload progress, and distinct UI states for `DETECTED`, `NO_WATER_PROBLEM`, `UNRELATED`, `UNCERTAIN` (with explicit coordinator manual-review opt-in), `IMAGE_QUALITY_ISSUE`, and API failure.

## Unified Prediction Schema

```json
{
  "modelVersion": "aquasentinel-mobilenetv3-binary-v2",
  "status": "DETECTED | NO_WATER_PROBLEM | UNRELATED | UNCERTAIN | IMAGE_QUALITY_ISSUE",
  "problemType": "PIPELINE_LEAKAGE",
  "confidence": 0.0,
  "manualReviewRequired": true,
  "reason": "Explanation of the prediction",
  "qualityStatus": "ACCEPTABLE",
  "predictions": []
}
```
