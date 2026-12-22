# AquaSentinel ML 2.0 — Model Training Guide (`MODEL_TRAINING_GUIDE.md`)

## Prerequisites

- Python 3.10+ with `torch`, `torchvision`, `onnxruntime`, `numpy`, `Pillow`
- Validated dataset in `ml-training/data/processed/split_annotations.csv`

## Preprocessing Specification

Defined in `ml-training/scripts/preprocessing.py` and `ml-training/configs/training_config.json`:
1. Decode image and apply EXIF orientation (`ImageOps.exif_transpose`).
2. Convert to `RGB`.
3. Resize preserving aspect ratio via `letterbox_pad` to `224x224` with pad color `(114, 114, 114)`.
4. Scale to `[0, 1]`, normalize with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`, layout `NCHW` `[1, 3, 224, 224]`.

## Training Commands

```powershell
# 1. Validate and prepare group-split dataset
python ml-training/scripts/validate_dataset.py
python ml-training/scripts/prepare_dataset.py

# 2. Train Stage 1 Relevance Classifier (mobilenet_v3_small, mobilenet_v3_large, or efficientnet_b0)
python ml-training/scripts/train_relevance.py --arch mobilenet_v3_large

# 3. Train Stage 2 Problem Classifier
python ml-training/scripts/train_classifier.py --arch mobilenet_v3_large

# 4. Export to ONNX (verifies PyTorch vs ONNX numerical parity)
python ml-training/scripts/export_onnx.py --checkpoint ml-training/experiments/relevance/relevance_mobilenet_v3_large_best.pt --onnx-out ml-training/experiments/relevance/relevance.onnx --config-out ml-training/experiments/relevance/relevance_config.json
python ml-training/scripts/export_onnx.py --checkpoint ml-training/experiments/problem/problem_mobilenet_v3_large_best.pt --onnx-out ml-training/experiments/problem/problem.onnx --config-out ml-training/experiments/problem/problem_config.json

# 5. Calibrate temperature on held-out validation split
python ml-training/scripts/calibrate.py --onnx ml-training/experiments/problem/problem.onnx --classes PIPELINE_LEAKAGE TAP_FAUCET_LEAKAGE TANK_LEAKAGE_OVERFLOW WATERLOGGING_FLOODING DRAINAGE_SEWAGE_OVERFLOW WATER_WASTAGE INFRASTRUCTURE_DAMAGE

# 6. Evaluate on held-out test split
python ml-training/scripts/evaluate.py --onnx ml-training/experiments/problem/problem.onnx --classes PIPELINE_LEAKAGE TAP_FAUCET_LEAKAGE TANK_LEAKAGE_OVERFLOW WATERLOGGING_FLOODING DRAINAGE_SEWAGE_OVERFLOW WATER_WASTAGE INFRASTRUCTURE_DAMAGE
```
