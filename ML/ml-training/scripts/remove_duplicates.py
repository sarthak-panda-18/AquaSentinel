"""Exact (SHA-256) and perceptual (dHash) duplicate detection for AquaSentinel."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageOps

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as img:
        gray = ImageOps.exif_transpose(img).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    val = 0
    bit = 0
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            if pixels[offset + col] > pixels[offset + col + 1]:
                val |= 1 << bit
            bit += 1
    return val


def dhash_similarity(h1: int, h2: int, total_bits: int = 64) -> float:
    dist = (h1 ^ h2).bit_count()
    return 1.0 - (dist / float(total_bits))


def move_to_dup_quarantine(src: Path, raw_dir: Path, dup_dir: Path) -> Path:
    try:
        rel = src.relative_to(raw_dir)
    except ValueError:
        rel = Path(src.name)
    dst = dup_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst = dst.with_name(f"{dst.stem}_{int(src.stat().st_mtime)}{dst.suffix}")
    shutil.move(str(src), str(dst))
    return dst


def find_and_handle_duplicates(
    cfg: Dict[str, Any],
    base_dir: Path = ML_TRAINING_ROOT,
    dry_run: bool = False,
) -> Dict[str, Any]:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], base_dir)
    dup_dir = resolve_path(cfg["dataset"]["rejected_dir"], base_dir) / "duplicates"
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    dup_cfg = cfg["duplicates"]
    exts = {e.lower() for e in cfg["validation"]["supported_extensions"]}

    hash_size = int(dup_cfg["dhash_size"])
    total_bits = hash_size * hash_size
    sim_thresh = float(dup_cfg["near_duplicate_similarity_threshold"])
    quarantine_exact = bool(dup_cfg["quarantine_exact_duplicates"])
    quarantine_near = bool(dup_cfg["quarantine_near_duplicates"])

    files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    seen_sha: Dict[str, Path] = {}
    unique_hashes: List[Tuple[Path, int]] = []
    exact_duplicates: List[Dict[str, Any]] = []
    near_duplicates: List[Dict[str, Any]] = []

    for p in files:
        sha = sha256_file(p)
        rel_p = p.relative_to(base_dir).as_posix()
        if sha in seen_sha:
            orig_rel = seen_sha[sha].relative_to(base_dir).as_posix()
            moved_to = None
            if quarantine_exact and not dry_run:
                moved_to = move_to_dup_quarantine(p, raw_dir, dup_dir).relative_to(base_dir).as_posix()
            exact_duplicates.append(
                {
                    "original": orig_rel,
                    "duplicate": rel_p,
                    "similarity": 1.0,
                    "quarantined_to": moved_to,
                }
            )
            continue
        seen_sha[sha] = p

        try:
            dh = compute_dhash(p, hash_size=hash_size)
        except Exception:
            continue

        matched_near = False
        for orig_p, orig_dh in unique_hashes:
            sim = dhash_similarity(dh, orig_dh, total_bits=total_bits)
            if sim >= sim_thresh:
                moved_to = None
                if quarantine_near and not dry_run:
                    moved_to = move_to_dup_quarantine(p, raw_dir, dup_dir).relative_to(base_dir).as_posix()
                near_duplicates.append(
                    {
                        "original": orig_p.relative_to(base_dir).as_posix(),
                        "candidate": rel_p,
                        "similarity": round(sim, 4),
                        "quarantined_to": moved_to,
                    }
                )
                matched_near = True
                break
        if not matched_near or not quarantine_near:
            unique_hashes.append((p, dh))

    report = {
        "total_images_checked": len(files),
        "exact_duplicate_count": len(exact_duplicates),
        "near_duplicate_count": len(near_duplicates),
        "similarity_threshold": sim_thresh,
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "duplicates_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[remove_duplicates] checked={len(files)} exact={len(exact_duplicates)} "
        f"near={len(near_duplicates)} -> {out_path}"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect exact and perceptual near-duplicates.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    find_and_handle_duplicates(cfg, ML_TRAINING_ROOT, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
