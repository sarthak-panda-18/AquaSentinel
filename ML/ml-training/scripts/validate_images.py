"""Image validation and quarantine script for AquaSentinel dataset pipeline.

Validates raw images against configs/dataset_config.yaml:
- Moves corrupted, unsupported, oversized, or too-small images to dataset/rejected/
- Flags (without rejecting) dark, blurry, or low-resolution images for human review
- Detects duplicate filenames and duplicate content hashes
- Writes reports/validation_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageOps

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_quality_metrics(img: Image.Image) -> Dict[str, float]:
    gray = np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR).convert("L"), dtype=np.float32)
    mean_brightness = float(np.mean(gray))
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    lap_var = float(np.var(lap))
    return {"mean_brightness": round(mean_brightness, 2), "laplacian_variance": round(lap_var, 2)}


def quarantine_file(src: Path, raw_dir: Path, rejected_dir: Path) -> Path:
    try:
        rel = src.relative_to(raw_dir)
    except ValueError:
        rel = Path(src.name)
    dst = rejected_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst = dst.with_name(f"{dst.stem}_{int(src.stat().st_mtime)}{dst.suffix}")
    shutil.move(str(src), str(dst))
    return dst


def validate_dataset(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT, dry_run: bool = False) -> Dict[str, Any]:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], base_dir)
    rejected_dir = resolve_path(cfg["dataset"]["rejected_dir"], base_dir)
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    val_cfg = cfg["validation"]

    supported_exts = {e.lower() for e in val_cfg["supported_extensions"]}
    supported_fmts = {fmt.upper() for fmt in val_cfg["supported_pil_formats"]}
    min_w = int(val_cfg["min_width"])
    min_h = int(val_cfg["min_height"])
    max_bytes = int(val_cfg["max_file_size_bytes"])
    dark_thresh = float(val_cfg["dark_mean_brightness_threshold"])
    blur_thresh = float(val_cfg["blur_laplacian_variance_threshold"])
    low_res_thresh = int(val_cfg["low_resolution_threshold"])

    all_files = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    filename_map: Dict[str, List[str]] = defaultdict(list)
    sha_map: Dict[str, List[str]] = defaultdict(list)

    valid_records: List[Dict[str, Any]] = []
    flagged_records: List[Dict[str, Any]] = []
    rejected_records: List[Dict[str, Any]] = []

    for p in all_files:
        rel_str = p.relative_to(base_dir).as_posix()
        filename_map[p.name.lower()].append(rel_str)

        reject_reason = None
        if p.suffix.lower() not in supported_exts:
            reject_reason = f"unsupported_extension:{p.suffix.lower()}"
        elif p.stat().st_size == 0:
            reject_reason = "empty_file"
        elif p.stat().st_size > max_bytes:
            reject_reason = f"oversized:{p.stat().st_size}"

        width = height = 0
        metrics: Dict[str, float] = {}
        flags: List[str] = []

        if reject_reason is None:
            try:
                with Image.open(p) as img:
                    fmt = (img.format or "").upper()
                    if fmt not in supported_fmts:
                        reject_reason = f"unsupported_pil_format:{fmt}"
                    else:
                        img.verify()
                if reject_reason is None:
                    with Image.open(p) as img:
                        oriented = ImageOps.exif_transpose(img).convert("RGB")
                        width, height = oriented.size
                        if width < min_w or height < min_h:
                            reject_reason = f"invalid_or_tiny_dimensions:{width}x{height}"
                        else:
                            metrics = compute_quality_metrics(oriented)
                            if metrics["mean_brightness"] < dark_thresh:
                                flags.append("DARK")
                            if metrics["laplacian_variance"] < blur_thresh:
                                flags.append("BLURRY")
                            if min(width, height) < low_res_thresh:
                                flags.append("LOW_RESOLUTION")
            except Exception as exc:
                reject_reason = f"corrupted_or_decode_error:{type(exc).__name__}"

        if reject_reason is not None:
            moved_to = rel_str if dry_run else quarantine_file(p, raw_dir, rejected_dir).relative_to(base_dir).as_posix()
            rejected_records.append({"path": rel_str, "moved_to": moved_to, "reason": reject_reason})
            continue

        sha = compute_sha256(p)
        sha_map[sha].append(rel_str)
        rec = {
            "path": rel_str,
            "width": width,
            "height": height,
            "sha256": sha,
            "quality_flags": flags,
            "quality": flags[0] if flags else "GOOD",
            **metrics,
        }
        valid_records.append(rec)
        if flags:
            flagged_records.append(rec)

    dup_filenames = {k: v for k, v in filename_map.items() if len(v) > 1}
    dup_contents = {k: v for k, v in sha_map.items() if len(v) > 1}

    report = {
        "total_scanned": len(all_files),
        "valid_count": len(valid_records),
        "rejected_count": len(rejected_records),
        "flagged_for_review_count": len(flagged_records),
        "duplicate_filename_groups": dup_filenames,
        "duplicate_content_groups": dup_contents,
        "rejected": rejected_records,
        "flagged_for_review": flagged_records,
        "valid_images": valid_records,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "validation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[validate_images] scanned={len(all_files)} valid={len(valid_records)} "
        f"rejected={len(rejected_records)} flagged_review={len(flagged_records)} -> {report_path}"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate raw dataset images.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    validate_dataset(cfg, ML_TRAINING_ROOT, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
