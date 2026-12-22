"""Post-hoc temperature scaling calibration on held-out validation logits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort

from evaluate import compute_ece, softmax_np
from preprocessing import PreprocessSpec, decode_image_with_exif, image_to_tensor


ROOT = Path(__file__).resolve().parent.parent


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.5, 5.0, 91):
        probs = softmax_np(logits / t)
        nll = -float(np.mean(np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate ONNX model probabilities using temperature scaling.")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, default=ROOT / "data" / "processed" / "split_annotations.csv")
    parser.add_argument("--label-col", default="problem_type")
    parser.add_argument("--classes", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "calibration.json")
    args = parser.parse_args()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    class_to_idx = {c: i for i, c in enumerate(args.classes)}
    spec = PreprocessSpec(resize_strategy="letterbox_pad")

    logits_list = []
    labels_list: List[int] = []
    if args.split_csv.exists():
        with open(args.split_csv, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if (row.get("split") or "").strip().lower() != "val":
                    continue
                lbl = (row.get(args.label_col) or "").strip()
                if lbl not in class_to_idx:
                    continue
                p = Path(row["image_path"])
                if not p.is_absolute():
                    p = ROOT.parent / p
                if p.is_file():
                    with open(p, "rb") as imgf:
                        tensor = image_to_tensor(decode_image_with_exif(imgf.read()), spec)
                    logits_list.append(session.run(None, {input_name: tensor})[0][0])
                    labels_list.append(class_to_idx[lbl])

    if not logits_list:
        result = {"status": "NO_VAL_DATA", "temperature": 1.0}
    else:
        logits_arr = np.asarray(logits_list, dtype=np.float32)
        labels_arr = np.asarray(labels_list, dtype=np.int64)
        ece_before = compute_ece(softmax_np(logits_arr), labels_arr)
        temp = fit_temperature(logits_arr, labels_arr)
        ece_after = compute_ece(softmax_np(logits_arr / temp), labels_arr)
        result = {
            "status": "CALIBRATED",
            "val_samples": len(labels_arr),
            "temperature": temp,
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
