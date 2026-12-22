"""Offline image preprocessing pipeline for AquaSentinel dataset.

Converts raw images to EXIF-oriented RGB, applies aspect-ratio-preserving
letterbox padding to 224x224, saves processed images to dataset/processed/,
and records normalization & tensor layout metadata in preprocessing_manifest.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image, ImageOps

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


def letterbox_resize(
    img: Image.Image,
    target_w: int,
    target_h: int,
    pad_rgb: Tuple[int, int, int],
) -> Image.Image:
    w, h = img.size
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), pad_rgb)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas


def preprocess_dataset(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT) -> Dict[str, Any]:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], base_dir)
    processed_dir = resolve_path(cfg["dataset"]["processed_dir"], base_dir)
    pp_cfg = cfg["preprocessing"]
    exts = {e.lower() for e in cfg["validation"]["supported_extensions"]}

    target_w = int(pp_cfg["target_width"])
    target_h = int(pp_cfg["target_height"])
    pad_rgb = tuple(int(c) for c in pp_cfg["pad_color_rgb"])
    apply_exif = bool(pp_cfg["apply_exif_orientation"])
    out_fmt = str(pp_cfg.get("output_format", "PNG")).upper()
    out_ext = ".png" if out_fmt == "PNG" else ".jpg"

    processed_count = 0
    failed_count = 0

    for src in sorted(raw_dir.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in exts:
            continue
        rel = src.relative_to(raw_dir)
        dst = (processed_dir / rel).with_suffix(out_ext)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(src) as img:
                if apply_exif:
                    img = ImageOps.exif_transpose(img)
                rgb = img.convert(pp_cfg["color_mode"])
                if pp_cfg["resize_strategy"] == "letterbox_pad":
                    out_img = letterbox_resize(rgb, target_w, target_h, pad_rgb)
                else:
                    out_img = rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)
                out_img.save(dst, format=out_fmt)
            processed_count += 1
        except Exception:
            failed_count += 1

    manifest = {
        "processed_count": processed_count,
        "failed_count": failed_count,
        "target_dimensions": [target_w, target_h],
        "color_mode": pp_cfg["color_mode"],
        "resize_strategy": pp_cfg["resize_strategy"],
        "pad_color_rgb": list(pad_rgb),
        "apply_exif_orientation": apply_exif,
        "normalization": pp_cfg["normalization"],
        "onnx_tensor_layout": "NCHW [1, 3, 224, 224]",
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "preprocessing_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[preprocess_images] processed={processed_count} failed={failed_count} -> {manifest_path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess raw images into dataset/processed/.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    preprocess_dataset(cfg, ML_TRAINING_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
