# AquaSentinel ML 2.0 — Repository Audit (`ML_AUDIT.md`)

**Date:** 2026-12-21  
**Scope:** Complete inspection of existing ML artifacts, inference services, backend integration, frontend upload workflow, and available image data.

---

## 1. Existing Model Architecture & Input/Output Specifications

Two ONNX models exist in the repository:

| Artifact | Purpose | Size | Architecture | Input Spec | Output Spec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dataset/aquasentinel_final.onnx` | Binary leak verification (`POSITIVE` / `NEGATIVE`) | 6.09 MB | `MobileNetV3-Small` (`aquasentinel-mobilenetv3-binary-v2`) | `input`: `float32[batch_size, 3, 224, 224]` (NCHW, RGB, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) | `logits`: `float32[batch_size, 2]` (`0=NEGATIVE`, `1=POSITIVE`) |
| `docs/aquasentinel_mobilenetv3.onnx` | Visual duplicate embedding extraction | 3.79 MB | `MobileNetV3` (`aquasentinel-mobilenetv3-oneclass-v1`) | `input_image`: `float32[batch, 224, 224, 3]` (NHWC, raw `[0, 255]` RGB) | `embedding`: `float32[batch, 576]` |

Configuration files:
- `dataset/model_config.json`: Defines `recommended_threshold: 0.6`, `resize_method: bilinear_224x224`, and ImageNet normalization.
- `docs/model_config.json`: Defines one-class centroid (576-dim) and cosine similarity threshold `0.541692` from an earlier one-class prototype (`val_mean_similarity: 0.6802`, `test_positive_recall: 0.9731`).

---

## 2. Availability of Original Training Scripts

- **Finding:** **No training scripts exist in the repository.**
- There is no `ml-training/` directory, no PyTorch/TensorFlow training code, no data preparation scripts, and no evaluation or calibration scripts.
- Only the exported `.onnx` binaries and `.json` config files are present.

---

## 3. Existing Dataset Contents & Label Distribution

- **Finding:** **No labeled training/validation/test dataset exists in the repository.**
- `dataset/` contains only `aquasentinel_final.onnx` and `model_config.json`.
- `backend/uploads/` contains 26 unlabeled files:
  - **19 files** are 3-byte placeholder/corrupted files (`UnidentifiedImageError`).
  - **7 files** are valid images (unlabeled). Running the baseline `aquasentinel_final.onnx` on these 7 valid images yields:
    - `POSITIVE` (`>= 0.60`): 3 files (all `0.7562`)
    - `UNCERTAIN` (`0.40–0.60`): 2 files (both `0.4951`)
    - `NEGATIVE` (`< 0.40`): 2 files (`0.1725`, `0.0455`)
- **Implication:** Because no labeled multi-class dataset (`PIPELINE_LEAKAGE`, `TAP_FAUCET_LEAKAGE`, `TANK_LEAKAGE_OVERFLOW`, `WATERLOGGING_FLOODING`, `DRAINAGE_SEWAGE_OVERFLOW`, `WATER_WASTAGE`, `INFRASTRUCTURE_DAMAGE`, `NO_WATER_PROBLEM`, `UNRELATED`) is present in the repo, a new production-ready multi-class model **cannot** be claimed until representative labeled data is collected and validated. We must build the complete `ml-training/` pipeline, preserve the existing working `aquasentinel_final.onnx` as baseline/rollback, and clearly report missing data.

---

## 4. Ability to Distinguish Unrelated Images

- **Finding:** `aquasentinel_final.onnx` is a binary classifier (`NEGATIVE` vs `POSITIVE`) with no explicit `UNRELATED`, `NO_WATER_PROBLEM`, `UNCERTAIN` (OOD), or `IMAGE_QUALITY_ISSUE` heads.
- Unrelated rejection currently relies solely on raw `softmax(logits)[1] < 0.40` (mapped to `NEGATIVE`) or `0.40 <= p < 0.60` (mapped to `UNCERTAIN`).
- **Risk:** Softmax probabilities are uncalibrated and overconfident on out-of-distribution (OOD) images, normal water scenes (lakes, pools, functioning taps), screenshots, or blurry/dark photos.

---

## 5. Java vs. Python Preprocessing Equivalence & Bugs

Inspecting `OnnxLeakMlService.java` vs. `ml-service/app.py` revealed **critical discrepancies**:

1. **Critical Bug in `ml-service/app.py` `/embed`:**
   - `docs/aquasentinel_mobilenetv3.onnx` expects `input_image` in **NHWC `[batch, 224, 224, 3]`** with raw `[0, 255]` pixel values (correctly implemented in `OnnxLeakMlService.runEmbedding`).
   - `ml-service/app.py` calls `preprocess()` (which outputs **NCHW `[1, 3, 224, 224]`** normalized with ImageNet mean/std) and passes it to `embedding_session.run(...)`, which fails with a tensor shape mismatch.
2. **Resizing Differences:**
   - `OnnxLeakMlService.java` uses multi-step half-downscaling (`Graphics2D` `VALUE_INTERPOLATION_BILINEAR`), whereas `ml-service/app.py` uses single-step `PIL.Image.resize((224, 224), Image.BILINEAR)`.
3. **Missing EXIF Orientation & Aspect Ratio Preservation:**
   - Neither Java (`ImageIO.read`) nor Python (`Image.open`) applies EXIF orientation tags, causing rotated mobile photos to be classified sideways.
   - Neither preserves aspect ratio (both squash/stretch non-square photos to `224x224`).
4. **Python Dependency Compatibility:**
   - `ml-service/requirements.txt` pins `onnxruntime==1.20.1`, which has no wheel on Python 3.14 (requires `onnxruntime>=1.24.1` or Python 3.10–3.12).

---

## 6. Frontend-to-Backend Communication

- `frontend/src/pages/ReportIssuePage.jsx` does **not** call `POST /api/ml/verify-leakage` or `GET /api/ml/model-info`.
- Instead, it renders a plain `<input type="file">`, submits `POST /api/issues` first, and then uploads the image via `POST /api/issues/{issueId}/media`.
- There is no drag-and-drop, no image preview, no pre-submission ML feedback, and no rejection/retry UI for unrelated or poor-quality images.

---

## 7. Impact of Current Model Results on Report Submission

- In `IssueService.addMedia(...)`, `leakMlAnalyzer.analyzeImage(imageBytes)` runs **after** the `WaterIssue` entity is already persisted.
- Results are stored on `WaterIssue` (`ml_verification_status`, `ml_leak_probability`, `ml_manual_review_required`, `ml_model_version`, `ml_embedding`, `ml_moderation_status`).
- If `manualReviewRequired` is `true` or status != `POSITIVE`, `AutomatedWorkflowService.processSubmissionAfterMl(...)` holds the issue for coordinator review instead of auto-dispatching a technician.
- **Risk:** Unrelated images, corrupted images, or normal water scenes still create database `WaterIssue` records before any ML check occurs.
- **Architecture Conflict:** `ml-service/app.py` runs as a standalone FastAPI service on port `8000`, while `OnnxLeakMlService.java` runs in-process inside Spring Boot on port `8080`. Neither calls the other, creating two uncoordinated inference paths.

---

## Summary of Identified Risks

| Risk | Severity | Mitigation in AquaSentinel ML 2.0 |
| :--- | :--- | :--- |
| No labeled training dataset in repo | High | Build complete `ml-training/` pipeline, validate/report missing data, preserve baseline ONNX for rollback |
| `ml-service/app.py` `/embed` shape crash | High | Fix `/embed` preprocessing to NHWC `[1, 224, 224, 3]` `[0, 255]` and add equivalence tests |
| Java/Python preprocessing drift & missing EXIF/letterbox | High | Define single preprocessing spec (EXIF + letterbox + RGB + layout) and verify Java/Python parity |
| Dual uncoordinated inference paths | Medium | Make Spring Boot delegate to `ml-service` (with in-process ONNX fallback) or unify behind one authoritative schema |
| Uncalibrated softmax & no quality/OOD gate | High | Add image quality gate (blur/darkness/corruption), temperature-scaled calibration, and OOD/relevance stage |
| No pre-submission UI feedback | Medium | Upgrade `ReportIssuePage.jsx` with upload-only drag-and-drop, preview, and state-driven ML verification |
