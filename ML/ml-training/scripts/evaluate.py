"""Evaluate any ONNX model on a labeled split (accuracy, precision, recall, macro F1, confusion matrix, PR-AUC, ECE, latency, size)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort

from preprocessing import PreprocessSpec, decode_image_with_exif, image_to_tensor


ROOT = Path(__file__).resolve().parent.parent


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float32)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > low) & (confidences <= high) if i > 0 else (confidences >= low) & (confidences <= high)
        prop = float(np.mean(in_bin))
        if prop > 0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_in_bin - conf_in_bin) * prop
    return float(ece)


def compute_pr_auc(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    positives = int(np.sum(y_true_bin))
    if positives == 0:
        return 0.0
    order = np.argsort(-y_score)
    y_sorted = y_true_bin[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def evaluate_onnx(
    onnx_path: Path,
    split_csv: Path,
    split_name: str,
    label_col: str,
    classes: List[str],
    spec: PreprocessSpec,
    temperature: float = 1.0,
) -> dict:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    class_to_idx = {c: i for i, c in enumerate(classes)}

    rows = []
    if split_csv.exists():
        with open(split_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (row.get("split") or "").strip().lower() != split_name:
                    continue
                lbl = (row.get(label_col) or "").strip()
                if lbl not in class_to_idx:
                    continue
                p = Path(row["image_path"])
                if not p.is_absolute():
                    p = ROOT.parent / p
                if p.is_file():
                    rows.append((p, class_to_idx[lbl]))

    if not rows:
        return {
            "onnx_path": str(onnx_path),
            "model_size_mb": round(onnx_path.stat().st_size / 1e6, 3),
            "split": split_name,
            "num_samples": 0,
            "status": "NO_EVAL_DATA",
        }

    all_probs = []
    all_labels = []
    latencies_ms = []

    for p, lbl in rows:
        with open(p, "rb") as f:
            img = decode_image_with_exif(f.read())
        tensor = image_to_tensor(img, spec)
        t0 = time.perf_counter()
        logits = session.run(None, {input_name: tensor})[0][0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        probs = softmax_np(logits / max(temperature, 1e-4))
        all_probs.append(probs)
        all_labels.append(lbl)

    probs_arr = np.asarray(all_probs, dtype=np.float32)
    labels_arr = np.asarray(all_labels, dtype=np.int64)
    preds_arr = np.argmax(probs_arr, axis=1)

    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for y_t, y_p in zip(labels_arr, preds_arr):
        cm[y_t, y_p] += 1

    per_class: Dict[str, dict] = {}
    f1s = []
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        pr_auc = compute_pr_auc((labels_arr == i).astype(np.int64), probs_arr[:, i])
        per_class[cname] = {
            "support": int(cm[i, :].sum()),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pr_auc": round(pr_auc, 4),
        }
        if cm[i, :].sum() > 0:
            f1s.append(f1)

    return {
        "onnx_path": str(onnx_path),
        "model_size_mb": round(onnx_path.stat().st_size / 1e6, 3),
        "split": split_name,
        "num_samples": len(rows),
        "accuracy": round(float(np.mean(preds_arr == labels_arr)), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "ece": round(compute_ece(probs_arr, labels_arr), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "per_class": per_class,
        "temperature": temperature,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ONNX model.")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, default=ROOT / "data" / "processed" / "split_annotations.csv")
    parser.add_argument("--split", default="test")
    parser.add_argument("--label-col", default="problem_type")
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--resize-strategy", default="letterbox_pad")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "eval_report.json")
    args = parser.parse_args()

    spec = PreprocessSpec(resize_strategy=args.resize_strategy)
    report = evaluate_onnx(args.onnx, args.split_csv, args.split, args.label_col, args.classes, spec, args.temperature)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
