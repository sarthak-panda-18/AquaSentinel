"""Canonical preprocessing specification for AquaSentinel ML 2.0.

Handles EXIF orientation, RGB conversion, aspect-ratio-preserving letterboxing,
normalization, and explicit tensor layout (NCHW or NHWC) so training and
inference stay strictly aligned.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEFAULT_PAD_RGB = (114, 114, 114)


@dataclass(frozen=True)
class PreprocessSpec:
    target_size: int = 224
    resize_strategy: str = "letterbox_pad"  # "letterbox_pad" or "bilinear_stretch"
    pad_color_rgb: Tuple[int, int, int] = DEFAULT_PAD_RGB
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    layout: str = "NCHW"  # "NCHW" or "NHWC"
    normalize: bool = True  # False keeps raw [0, 255] float32 (for legacy embedder)


def decode_image_with_exif(image_bytes: bytes) -> Image.Image:
    """Decode bytes into an EXIF-oriented RGB PIL Image."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def resize_with_letterbox(
    img: Image.Image,
    target_size: int = 224,
    pad_color_rgb: Tuple[int, int, int] = DEFAULT_PAD_RGB,
) -> Image.Image:
    """Resize preserving aspect ratio and pad symmetrically to target_size x target_size."""
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {w}x{h}")
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), pad_color_rgb)
    paste_x = (target_size - new_w) // 2
    paste_y = (target_size - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def image_to_tensor(img: Image.Image, spec: PreprocessSpec) -> np.ndarray:
    """Convert PIL RGB Image to float32 numpy tensor matching PreprocessSpec."""
    if spec.resize_strategy == "letterbox_pad":
        processed = resize_with_letterbox(img, spec.target_size, spec.pad_color_rgb)
    elif spec.resize_strategy == "bilinear_stretch":
        processed = img.resize((spec.target_size, spec.target_size), Image.Resampling.BILINEAR)
    else:
        raise ValueError(f"Unsupported resize_strategy: {spec.resize_strategy}")

    arr = np.asarray(processed, dtype=np.float32)
    if spec.normalize:
        mean = np.asarray(spec.mean, dtype=np.float32)
        std = np.asarray(spec.std, dtype=np.float32)
        arr = (arr / 255.0 - mean) / std

    if spec.layout == "NCHW":
        arr = np.transpose(arr, (2, 0, 1))
    elif spec.layout == "NHWC":
        pass
    else:
        raise ValueError(f"Unsupported layout: {spec.layout}")

    return np.expand_dims(arr, axis=0).astype(np.float32)
