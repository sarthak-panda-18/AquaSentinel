"""Calibrated hierarchical decision logic for AquaSentinel ML 2.0."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from preprocessing import QualityAssessment


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-4)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b) / (na * nb), -1.0, 1.0))


def decide_hierarchical(
    quality: QualityAssessment,
    model_version: str,
    relevance_probs: Optional[Dict[str, float]] = None,
    problem_probs: Optional[Dict[str, float]] = None,
    binary_positive_prob: Optional[float] = None,
    ood_centroid_similarity: Optional[float] = None,
    positive_threshold: float = 0.60,
    uncertain_low_threshold: float = 0.40,
    ood_similarity_threshold: float = 0.42,
) -> dict:
    """Produce unified ML 2.0 prediction payload from quality, relevance, and problem outputs."""
    if quality.quality_status != "ACCEPTABLE":
        return {
            "modelVersion": model_version,
            "status": "IMAGE_QUALITY_ISSUE",
            "problemType": "UNCERTAIN",
            "confidence": 0.0,
            "manualReviewRequired": False,
            "reason": quality.reason,
            "qualityStatus": quality.quality_status,
            "predictions": [],
            "verificationStatus": "UNCERTAIN",
            "leakProbability": 0.0,
        }

    # Mode A: Water-source-first hierarchical decision
    if relevance_probs is not None:
        rel_sorted = sorted(relevance_probs.items(), key=lambda x: x[1], reverse=True)
        water_prob = float(relevance_probs.get("WATER_PROBLEM", 0.0))
        normal_water_prob = float(relevance_probs.get("NO_WATER_PROBLEM", 0.0))
        unrelated_prob = float(relevance_probs.get("UNRELATED", 0.0))
        water_source_prob = min(1.0, water_prob + normal_water_prob)

        # 1. Negative / unrelated check (no water source)
        if unrelated_prob >= 0.50 or (
            ood_centroid_similarity is not None and ood_centroid_similarity < 0.42 and water_prob < 0.90
        ):
            return {
                "modelVersion": model_version,
                "status": "UNRELATED",
                "problemType": "UNRELATED",
                "confidence": round(max(unrelated_prob, 1.0 - water_source_prob), 4),
                "manualReviewRequired": False,
                "reason": "No water source detected; the image appears unrelated to water infrastructure.",
                "qualityStatus": quality.quality_status,
                "predictions": [{"label": k, "probability": round(v, 4)} for k, v in rel_sorted],
                "verificationStatus": "NEGATIVE",
                "leakProbability": round(water_prob, 4),
            }

        # 2. No confirmed water source -> mark as UNCERTAIN (unclear) for reference / review
        if water_source_prob < 0.75 or (
            ood_centroid_similarity is not None and ood_centroid_similarity < 0.48 and water_prob < 0.85
        ):
            return {
                "modelVersion": model_version,
                "status": "UNCERTAIN",
                "problemType": "UNCERTAIN",
                "confidence": round(water_source_prob, 4),
                "manualReviewRequired": True,
                "reason": "No confirmed water source detected; marked as unclear for reference and coordinator review.",
                "qualityStatus": quality.quality_status,
                "predictions": [{"label": k, "probability": round(v, 4)} for k, v in rel_sorted],
                "verificationStatus": "UNCERTAIN",
                "leakProbability": round(water_prob, 4),
            }

        # 3. Water source confirmed -> distinguish normal water scene vs specific water problem
        if normal_water_prob >= 0.50 and normal_water_prob > water_prob:
            return {
                "modelVersion": model_version,
                "status": "NO_WATER_PROBLEM",
                "problemType": "NO_WATER_PROBLEM",
                "confidence": round(normal_water_prob, 4),
                "manualReviewRequired": False,
                "reason": "Water source detected, but it appears to be a normal scene without an infrastructure problem.",
                "qualityStatus": quality.quality_status,
                "predictions": [{"label": k, "probability": round(v, 4)} for k, v in rel_sorted],
                "verificationStatus": "NEGATIVE",
                "leakProbability": round(water_prob, 4),
            }

        if water_prob >= 0.55 and problem_probs is not None:
            prob_sorted = sorted(problem_probs.items(), key=lambda x: x[1], reverse=True)
            top_prob_lbl, top_prob_val = prob_sorted[0]
            second_prob_val = prob_sorted[1][1] if len(prob_sorted) > 1 else 0.0
            if top_prob_val >= 0.55 and (top_prob_val - second_prob_val) >= 0.15:
                return {
                    "modelVersion": model_version,
                    "status": "DETECTED",
                    "problemType": top_prob_lbl,
                    "confidence": round(top_prob_val, 4),
                    "manualReviewRequired": False,
                    "reason": f"Water source confirmed; detected {top_prob_lbl.replace('_', ' ').lower()} ({top_prob_val:.0%}).",
                    "qualityStatus": quality.quality_status,
                    "predictions": [{"label": k, "probability": round(v, 4)} for k, v in prob_sorted[:5]],
                    "verificationStatus": "POSITIVE",
                    "leakProbability": round(water_prob, 4),
                }
            return {
                "modelVersion": model_version,
                "status": "DETECTED",
                "problemType": top_prob_lbl,
                "confidence": round(water_prob, 4),
                "manualReviewRequired": True,
                "reason": f"Water problem detected ({water_prob:.0%}); most likely {top_prob_lbl.replace('_', ' ').lower()} (coordinator subtype confirmation recommended).",
                "qualityStatus": quality.quality_status,
                "predictions": [{"label": k, "probability": round(v, 4)} for k, v in prob_sorted[:5]],
                "verificationStatus": "POSITIVE",
                "leakProbability": round(water_prob, 4),
            }

        return {
            "modelVersion": model_version,
            "status": "UNCERTAIN",
            "problemType": "UNCERTAIN",
            "confidence": round(water_source_prob, 4),
            "manualReviewRequired": True,
            "reason": "Water source is unclear or lacks sufficient visual evidence. Marked for coordinator review.",
            "qualityStatus": quality.quality_status,
            "predictions": [{"label": k, "probability": round(v, 4)} for k, v in rel_sorted],
            "verificationStatus": "UNCERTAIN",
            "leakProbability": round(water_prob, 4),
        }

    # Mode B: Baseline binary ONNX verifier + MobileNetV3 embedding OOD check
    prob = float(binary_positive_prob or 0.0)
    rounded_prob = round(prob, 4)
    ood_ok = ood_centroid_similarity is None or ood_centroid_similarity >= ood_similarity_threshold

    preds: List[dict] = [
        {"label": "WATER_PROBLEM", "probability": rounded_prob},
        {"label": "NON_LEAK_OR_UNRELATED", "probability": round(1.0 - prob, 4)},
    ]

    if rounded_prob >= positive_threshold and ood_ok:
        return {
            "modelVersion": model_version,
            "status": "DETECTED",
            "problemType": "PIPELINE_LEAKAGE",
            "confidence": rounded_prob,
            "manualReviewRequired": False,
            "reason": "Baseline binary verifier detected a probable water leakage issue.",
            "qualityStatus": quality.quality_status,
            "predictions": preds,
            "verificationStatus": "POSITIVE",
            "leakProbability": rounded_prob,
        }

    if rounded_prob >= uncertain_low_threshold:
        return {
            "modelVersion": model_version,
            "status": "UNCERTAIN",
            "problemType": "UNCERTAIN",
            "confidence": rounded_prob,
            "manualReviewRequired": True,
            "reason": "Visual evidence is uncertain. Please upload a clearer photograph or submit for coordinator manual review.",
            "qualityStatus": quality.quality_status,
            "predictions": preds,
            "verificationStatus": "UNCERTAIN",
            "leakProbability": rounded_prob,
        }

    return {
        "modelVersion": model_version,
        "status": "UNRELATED",
        "problemType": "UNRELATED",
        "confidence": round(1.0 - prob, 4),
        "manualReviewRequired": True,
        "reason": "The uploaded image does not appear to contain a reportable water problem.",
        "qualityStatus": quality.quality_status,
        "predictions": preds,
        "verificationStatus": "NEGATIVE",
        "leakProbability": rounded_prob,
    }
