"""Reusable, testable image validation, quality assessment, and ONNX preprocessing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps


MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB
MIN_DIMENSION = 64
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
DEFAULT_PAD_RGB = (114, 114, 114)


@dataclass(frozen=True)
class QualityAssessment:
    quality_status: str  # ACCEPTABLE, BLURRY, TOO_DARK, OVEREXPOSED, LOW_CONTRAST, CORRUPTED, UNSUPPORTED_FORMAT
    laplacian_variance: float
    mean_brightness: float
    contrast_std: float
    width: int
    height: int
    reason: str


class ImageValidationError(ValueError):
    def __init__(self, message: str, status_code: int = 400, quality_status: str = "CORRUPTED"):
        super().__init__(message)
        self.status_code = status_code
        self.quality_status = quality_status


def validate_and_decode(image_bytes: bytes, max_bytes: int = MAX_IMAGE_BYTES) -> Image.Image:
    """Validate file size, format, dimensions, and decode with EXIF orientation applied."""
    if not image_bytes:
        raise ImageValidationError("Uploaded file is empty.", 400, "CORRUPTED")
    if len(image_bytes) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            413,
            "OVERSIZED",
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{fmt or 'UNKNOWN'}'. Allowed formats: JPEG, PNG, WEBP.",
                    400,
                    "UNSUPPORTED_FORMAT",
                )
            img.load()
            oriented = ImageOps.exif_transpose(img).convert("RGB")
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Corrupted or unreadable image file: {exc}", 400, "CORRUPTED") from exc

    w, h = oriented.size
    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        raise ImageValidationError(
            f"Image resolution ({w}x{h}) is too small; minimum is {MIN_DIMENSION}x{MIN_DIMENSION}.",
            400,
            "TOO_SMALL",
        )
    return oriented


def assess_image_quality(img: Image.Image) -> QualityAssessment:
    """Compute objective blur, brightness, and contrast metrics."""
    w, h = img.size
    gray_img = img.resize((224, 224), Image.Resampling.BILINEAR).convert("L")
    gray = np.asarray(gray_img, dtype=np.float32)

    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # 3x3 discrete Laplacian kernel for sharpness / blur detection
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    lap_var = float(np.var(lap))

    if contrast_std < 8.0:
        return QualityAssessment(
            "LOW_CONTRAST", lap_var, mean_brightness, contrast_std, w, h,
            "Image appears nearly blank or has insufficient visual detail."
        )
    if mean_brightness < 20.0:
        return QualityAssessment(
            "TOO_DARK", lap_var, mean_brightness, contrast_std, w, h,
            "Image is too dark to verify a water issue. Please upload a well-lit photograph."
        )
    if mean_brightness > 246.0:
        return QualityAssessment(
            "OVEREXPOSED", lap_var, mean_brightness, contrast_std, w, h,
            "Image is severely overexposed. Please upload a clearer photograph."
        )
    if lap_var < 22.0:
        return QualityAssessment(
            "BLURRY", lap_var, mean_brightness, contrast_std, w, h,
            "Image is too blurry to verify details. Please upload a sharper photograph."
        )
    return QualityAssessment(
        "ACCEPTABLE", lap_var, mean_brightness, contrast_std, w, h,
        "Image quality is acceptable for analysis."
    )


def resize_with_letterbox(
    img: Image.Image,
    target_size: int = 224,
    pad_color_rgb: Tuple[int, int, int] = DEFAULT_PAD_RGB,
) -> Image.Image:
    w, h = img.size
    scale = min(target_size / w, target_size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), pad_color_rgb)
    canvas.paste(resized, ((target_size - new_w) // 2, (target_size - new_h) // 2))
    return canvas


def prepare_classifier_tensor(
    img: Image.Image,
    target_size: int = 224,
    resize_method: str = "letterbox_pad",
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Return NCHW [1, 3, H, W] float32 normalized tensor."""
    if resize_method == "letterbox_pad":
        processed = resize_with_letterbox(img, target_size)
    else:
        processed = img.resize((target_size, target_size), Image.Resampling.BILINEAR)

    arr = np.asarray(processed, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0).astype(np.float32)


def prepare_embedding_tensor(img: Image.Image, target_size: int = 224) -> np.ndarray:
    """Return NHWC [1, H, W, 3] float32 raw [0, 255] tensor matching docs/aquasentinel_mobilenetv3.onnx."""
    processed = img.resize((target_size, target_size), Image.Resampling.BILINEAR)
    arr = np.asarray(processed, dtype=np.float32)
    return np.expand_dims(arr, axis=0).astype(np.float32)
