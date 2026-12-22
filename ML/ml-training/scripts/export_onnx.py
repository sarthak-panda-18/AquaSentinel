"""Export trained PyTorch checkpoint to ONNX and verify PyTorch vs ONNX parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from train_common import build_backbone


ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Export PyTorch checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx-out", type=Path, required=True)
    parser.add_argument("--config-out", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    import torch

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    arch = ckpt["arch"]
    classes = ckpt["classes"]
    model = build_backbone(arch, num_classes=len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    args.onnx_out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.onnx_out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=args.opset,
    )

    with torch.no_grad():
        pt_out = model(dummy).numpy()
    ort_sess = ort.InferenceSession(str(args.onnx_out), providers=["CPUExecutionProvider"])
    ort_out = ort_sess.run(None, {"input": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    cfg = {
        "model_version": f"aquasentinel-{ckpt['task']}-{arch}-v1",
        "architecture": arch,
        "task": ckpt["task"],
        "input_dimensions": [1, 3, 224, 224],
        "input_tensor_name": "input",
        "output_tensor_name": "logits",
        "color_channel_order": "RGB",
        "resize_method": "letterbox_pad",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "class_mapping": {str(i): c for i, c in enumerate(classes)},
        "temperature": 1.0,
        "onnx_max_diff": max_diff,
    }
    args.config_out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.config_out, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    print(f"[OK] Exported {args.onnx_out} (max_diff={max_diff:.2e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
