"""AquaSentinel ML 2.0 FastAPI Inference Service."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from decision import cosine_similarity, decide_hierarchical, softmax
from preprocessing import (
    ImageValidationError,
    assess_image_quality,
    prepare_classifier_tensor,
    prepare_embedding_tensor,
    validate_and_decode,
)


BASE_DIR = Path(__file__).resolve().parent.parent
VERIFIER_PATH = Path(os.getenv("VERIFIER_MODEL_PATH", BASE_DIR / "dataset" / "aquasentinel_final.onnx"))
EMBEDDING_PATH = Path(os.getenv("EMBEDDING_MODEL_PATH", BASE_DIR / "docs" / "aquasentinel_mobilenetv3.onnx"))
CONFIG_PATH = Path(os.getenv("MODEL_CONFIG_PATH", BASE_DIR / "dataset" / "model_config.json"))
ONECLASS_CONFIG_PATH = Path(os.getenv("ONECLASS_CONFIG_PATH", BASE_DIR / "docs" / "model_config.json"))

RELEVANCE_MODEL_PATH = os.getenv(
    "RELEVANCE_MODEL_PATH",
    str(BASE_DIR / "ml-training" / "experiments" / "relevance" / "relevance.onnx"),
)
RELEVANCE_CONFIG_PATH = os.getenv(
    "RELEVANCE_CONFIG_PATH",
    str(BASE_DIR / "ml-training" / "experiments" / "relevance" / "relevance_config.json"),
)
PROBLEM_MODEL_PATH = os.getenv(
    "PROBLEM_MODEL_PATH",
    str(BASE_DIR / "ml-training" / "experiments" / "problem" / "problem.onnx"),
)
PROBLEM_CONFIG_PATH = os.getenv(
    "PROBLEM_CONFIG_PATH",
    str(BASE_DIR / "ml-training" / "experiments" / "problem" / "problem_config.json"),
)

UNCERTAIN_LOW = float(os.getenv("UNCERTAIN_LOW_THRESHOLD", "0.40"))
POSITIVE_DEFAULT = float(os.getenv("POSITIVE_THRESHOLD", "0.60"))


class ModelRegistry:
    def __init__(self) -> None:
        self.verifier_session: Optional[ort.InferenceSession] = None
        self.embedding_session: Optional[ort.InferenceSession] = None
        self.relevance_session: Optional[ort.InferenceSession] = None
        self.problem_session: Optional[ort.InferenceSession] = None

        self.model_version: str = "aquasentinel-mobilenetv3-binary-v2"
        self.input_name: str = "input"
        self.resize_method: str = "bilinear_224x224"
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.positive_threshold: float = POSITIVE_DEFAULT
        self.temperature: float = 1.0

        self.embedding_input_name: str = "input_image"
        self.ood_centroid: Optional[np.ndarray] = None
        self.ood_threshold: float = 0.42

        self.relevance_classes: List[str] = []
        self.relevance_input_name: str = "input"
        self.relevance_temperature: float = 1.0

        self.problem_classes: List[str] = []
        self.problem_input_name: str = "input"
        self.problem_temperature: float = 1.0

    def load(self) -> None:
        if CONFIG_PATH.is_file():
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.model_version = cfg.get("model_version", self.model_version)
            self.input_name = cfg.get("input_tensor_name", self.input_name)
            self.resize_method = cfg.get("resize_method", self.resize_method)
            self.mean = tuple(cfg.get("normalization_mean", self.mean))
            self.std = tuple(cfg.get("normalization_std", self.std))
            self.positive_threshold = float(cfg.get("recommended_threshold", POSITIVE_DEFAULT))
            self.temperature = float(cfg.get("temperature", 1.0))

        if VERIFIER_PATH.is_file():
            self.verifier_session = ort.InferenceSession(str(VERIFIER_PATH), providers=["CPUExecutionProvider"])
            self.input_name = self.verifier_session.get_inputs()[0].name

        if EMBEDDING_PATH.is_file():
            self.embedding_session = ort.InferenceSession(str(EMBEDDING_PATH), providers=["CPUExecutionProvider"])
            self.embedding_input_name = self.embedding_session.get_inputs()[0].name

        if ONECLASS_CONFIG_PATH.is_file():
            with open(ONECLASS_CONFIG_PATH, "r", encoding="utf-8") as f:
                oc = json.load(f)
            if "centroid" in oc:
                self.ood_centroid = np.asarray(oc["centroid"], dtype=np.float32)

        if RELEVANCE_MODEL_PATH and Path(RELEVANCE_MODEL_PATH).is_file():
            self.relevance_session = ort.InferenceSession(RELEVANCE_MODEL_PATH, providers=["CPUExecutionProvider"])
            self.relevance_input_name = self.relevance_session.get_inputs()[0].name
            if RELEVANCE_CONFIG_PATH and Path(RELEVANCE_CONFIG_PATH).is_file():
                with open(RELEVANCE_CONFIG_PATH, "r", encoding="utf-8") as f:
                    rc = json.load(f)
                mapping = rc.get("class_mapping", {})
                self.relevance_classes = [mapping[str(i)] for i in range(len(mapping))]
                self.relevance_temperature = float(rc.get("temperature", 1.0))
                self.model_version = rc.get("model_version", self.model_version)

        if PROBLEM_MODEL_PATH and Path(PROBLEM_MODEL_PATH).is_file():
            self.problem_session = ort.InferenceSession(PROBLEM_MODEL_PATH, providers=["CPUExecutionProvider"])
            self.problem_input_name = self.problem_session.get_inputs()[0].name
            if PROBLEM_CONFIG_PATH and Path(PROBLEM_CONFIG_PATH).is_file():
                with open(PROBLEM_CONFIG_PATH, "r", encoding="utf-8") as f:
                    pc = json.load(f)
                mapping = pc.get("class_mapping", {})
                self.problem_classes = [mapping[str(i)] for i in range(len(mapping))]
                self.problem_temperature = float(pc.get("temperature", 1.0))


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    registry.load()
    yield


app = FastAPI(title="AquaSentinel ML 2.0 Service", version="2.0.0", lifespan=lifespan)


@app.exception_handler(ImageValidationError)
async def handle_image_validation_error(_request, exc: ImageValidationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "modelVersion": registry.model_version,
            "status": "IMAGE_QUALITY_ISSUE",
            "problemType": "UNCERTAIN",
            "confidence": 0.0,
            "manualReviewRequired": False,
            "reason": str(exc),
            "qualityStatus": exc.quality_status,
            "predictions": [],
        },
    )


@app.get("/health")
def health():
    return {
        "status": "ok" if registry.verifier_session is not None else "degraded",
        "modelVersion": registry.model_version,
        "positiveThreshold": registry.positive_threshold,
        "uncertainLowThreshold": UNCERTAIN_LOW,
        "hierarchicalModelsLoaded": registry.relevance_session is not None and registry.problem_session is not None,
        "embeddingModelLoaded": registry.embedding_session is not None,
    }


@app.get("/version")
@app.get("/model-info")
def model_info():
    return {
        "modelVersion": registry.model_version,
        "architecture": "Hierarchical-ONNX" if registry.relevance_session else "MobileNetV3-Small-Baseline",
        "resizeMethod": registry.resize_method,
        "positiveThreshold": registry.positive_threshold,
        "uncertainLowThreshold": UNCERTAIN_LOW,
        "hierarchicalModelsLoaded": registry.relevance_session is not None and registry.problem_session is not None,
        "taxonomy": [
            "PIPELINE_LEAKAGE",
            "TAP_FAUCET_LEAKAGE",
            "TANK_LEAKAGE_OVERFLOW",
            "WATERLOGGING_FLOODING",
            "DRAINAGE_SEWAGE_OVERFLOW",
            "WATER_WASTAGE",
            "INFRASTRUCTURE_DAMAGE",
            "NO_WATER_PROBLEM",
            "UNRELATED",
            "UNCERTAIN",
        ],
    }


def _analyze_bytes(image_bytes: bytes) -> dict:
    if registry.verifier_session is None and registry.relevance_session is None:
        raise HTTPException(status_code=503, detail="No ONNX classification model is loaded.")

    img = validate_and_decode(image_bytes)
    quality = assess_image_quality(img)

    if quality.quality_status != "ACCEPTABLE":
        return decide_hierarchical(quality=quality, model_version=registry.model_version)

    ood_sim: Optional[float] = None
    if registry.embedding_session is not None and registry.ood_centroid is not None:
        emb_tensor = prepare_embedding_tensor(img)
        vec = registry.embedding_session.run(None, {registry.embedding_input_name: emb_tensor})[0].reshape(-1)
        ood_sim = cosine_similarity(vec, registry.ood_centroid)

    if registry.relevance_session is not None and registry.problem_session is not None:
        tensor = prepare_classifier_tensor(img, resize_method="letterbox_pad", mean=registry.mean, std=registry.std)
        rel_logits = registry.relevance_session.run(None, {registry.relevance_input_name: tensor})[0][0]
        rel_p = softmax(rel_logits, registry.relevance_temperature)
        rel_map: Dict[str, float] = {cls: float(rel_p[i]) for i, cls in enumerate(registry.relevance_classes)}

        prob_logits = registry.problem_session.run(None, {registry.problem_input_name: tensor})[0][0]
        prob_p = softmax(prob_logits, registry.problem_temperature)
        prob_map: Dict[str, float] = {cls: float(prob_p[i]) for i, cls in enumerate(registry.problem_classes)}

        return decide_hierarchical(
            quality=quality,
            model_version=registry.model_version,
            relevance_probs=rel_map,
            problem_probs=prob_map,
            ood_centroid_similarity=ood_sim,
        )

    tensor = prepare_classifier_tensor(img, resize_method=registry.resize_method, mean=registry.mean, std=registry.std)
    logits = registry.verifier_session.run(None, {registry.input_name: tensor})[0][0]
    probs = softmax(logits, registry.temperature)
    return decide_hierarchical(
        quality=quality,
        model_version=registry.model_version,
        binary_positive_prob=float(probs[1]),
        ood_centroid_similarity=ood_sim,
        positive_threshold=registry.positive_threshold,
        uncertain_low_threshold=UNCERTAIN_LOW,
        ood_similarity_threshold=registry.ood_threshold,
    )


@app.post("/analyze")
@app.post("/verify")
async def verify(file: UploadFile = File(...)):
    return _analyze_bytes(await file.read())


@app.post("/embed")
async def embed(file: UploadFile = File(...)):
    if registry.embedding_session is None:
        raise HTTPException(status_code=503, detail="Embedding ONNX model is not loaded.")
    img = validate_and_decode(await file.read())
    tensor = prepare_embedding_tensor(img)
    vec = registry.embedding_session.run(None, {registry.embedding_input_name: tensor})[0].reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return {
        "embedding": vec.tolist(),
        "dimension": int(vec.shape[0]),
    }
