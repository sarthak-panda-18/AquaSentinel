"""Train Stage 2 water-problem multi-class classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from train_common import load_split_rows, train_model


ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage 2 water-problem classifier.")
    parser.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"])
    parser.add_argument("--split-csv", type=Path, default=ROOT / "data" / "processed" / "split_annotations.csv")
    parser.add_argument("--dataset-config", type=Path, default=ROOT / "configs" / "dataset_config.json")
    parser.add_argument("--training-config", type=Path, default=ROOT / "configs" / "training_config.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "problem")
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except ImportError as exc:
        print(f"[ERROR] PyTorch/torchvision required for training: {exc}")
        return 1

    with open(args.dataset_config, "r", encoding="utf-8") as f:
        ds_cfg = json.load(f)
    with open(args.training_config, "r", encoding="utf-8") as f:
        tr_cfg = json.load(f)

    classes = ds_cfg["trainable_problem_classes"]
    splits = load_split_rows(args.split_csv, "problem_type", classes, ROOT.parent)
    ckpt = train_model(args.arch, classes, splits, tr_cfg, args.out_dir, "problem")
    return 0 if ckpt is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
