# AquaSentinel ML 2.0 — Deployment Guide (`ML_DEPLOYMENT_GUIDE.md`)

## CPU Inference Requirements

- **ML Service:** Python 3.10+, `onnxruntime>=1.20.1` (`CPUExecutionProvider`), FastAPI + Uvicorn.
- **Backend:** Java 17+, Spring Boot 3.4.5, `com.microsoft.onnxruntime:onnxruntime:1.20.0`.
- **Frontend:** Node.js 18+, React 19 + Vite 6.

## Exact Run Commands

### 1. Start ML Service (`ml-service/`)
```powershell
cd ml-service
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### 2. Start Backend (`backend/`)
```powershell
cd backend
.\mvnw.cmd spring-boot:run
```
Ensure `backend/src/main/resources/application.properties` includes `app.ml.service-url=http://localhost:8000` (falls back to in-process ONNX if `ml-service` is stopped).

### 3. Start Frontend (`frontend/`)
```powershell
cd frontend
npm install
npm run dev
```

## Model Versioning & Safe Rollback

- `dataset/aquasentinel_final.onnx` is preserved untouched as the baseline/rollback model.
- To enable newly trained Stage 1 & Stage 2 models, set `RELEVANCE_MODEL_PATH`, `RELEVANCE_CONFIG_PATH`, `PROBLEM_MODEL_PATH`, and `PROBLEM_CONFIG_PATH` environment variables on `ml-service`.
- To roll back immediately to the baseline binary classifier, unset those environment variables and restart `ml-service`.
