"""Compute comprehensive dataset statistics and warnings for AquaSentinel."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


def bucket_resolution(w: int, h: int) -> str:
    m = min(w, h)
    if m < 224:
        return "<224px"
    if m < 512:
        return "224-511px"
    if m < 1024:
        return "512-1023px"
    return ">=1024px"


def compute_statistics(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT) -> Dict[str, Any]:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], base_dir)
    rejected_dir = resolve_path(cfg["dataset"]["rejected_dir"], base_dir)
    labels_path = resolve_path(cfg["dataset"]["labels_file"], base_dir)
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    exts = {e.lower() for e in cfg["validation"]["supported_extensions"]}
    min_warn = int(cfg["splitting"]["min_samples_per_class_warning"])

    raw_files = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    rejected_files = sorted(p for p in rejected_dir.rglob("*") if p.is_file()) if rejected_dir.exists() else []

    rows: List[Dict[str, str]] = []
    if labels_path.is_file():
        with open(labels_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    cat_counts: Counter = Counter()
    qual_counts: Counter = Counter()
    sev_counts: Counter = Counter()
    verified_counts: Counter = Counter()
    review_counts: Counter = Counter()
    annotated_paths = set()

    for r in rows:
        cat_counts[r.get("primary_label", "MISSING")] += 1
        qual_counts[r.get("quality", "UNKNOWN")] += 1
        sev_counts[r.get("severity", "UNKNOWN")] += 1
        verified_counts[str(r.get("verified", "false")).lower()] += 1
        review_counts[r.get("review_status", "CONFIRMED")] += 1
        if r.get("image_path"):
            annotated_paths.add(r["image_path"])

    missing_annotations = [
        p.relative_to(base_dir).as_posix()
        for p in raw_files
        if p.relative_to(base_dir).as_posix() not in annotated_paths
    ]

    res_buckets: Counter = Counter()
    val_report_path = reports_dir / "validation_report.json"
    if val_report_path.is_file():
        with open(val_report_path, "r", encoding="utf-8") as f:
            vr = json.load(f)
        for rec in vr.get("valid_images", []):
            res_buckets[bucket_resolution(int(rec["width"]), int(rec["height"]))] += 1

    dup_exact = dup_near = 0
    dup_report_path = reports_dir / "duplicates_report.json"
    if dup_report_path.is_file():
        with open(dup_report_path, "r", encoding="utf-8") as f:
            dr = json.load(f)
        dup_exact = int(dr.get("exact_duplicate_count", 0))
        dup_near = int(dr.get("near_duplicate_count", 0))

    split_counts = {"train": 0, "validation": 0, "test": 0}
    leakage_count = 0
    split_report_path = reports_dir / "split_report.json"
    if split_report_path.is_file():
        with open(split_report_path, "r", encoding="utf-8") as f:
            sr = json.load(f)
        split_counts = sr.get("split_counts", split_counts)
        leakage_count = int(sr.get("incident_leakage_count", 0))

    imbalance_warnings = [
        f"Category '{cat}' has {cat_counts.get(cat, 0)} images (< {min_warn} minimum warning threshold)."
        for cat in cfg["taxonomy"]["primary_categories"]
        if cat_counts.get(cat, 0) < min_warn
    ]
    leakage_warnings = (
        [f"Detected {leakage_count} incident_id group(s) appearing across multiple splits."]
        if leakage_count > 0
        else []
    )

    stats = {
        "total_raw_images": len(raw_files),
        "total_annotated_rows": len(rows),
        "rejected_images_count": len(rejected_files),
        "verified_images_count": verified_counts.get("true", 0),
        "unverified_images_count": verified_counts.get("false", 0),
        "uncertain_review_count": review_counts.get("UNCERTAIN", 0),
        "missing_annotations_count": len(missing_annotations),
        "missing_annotations_sample": missing_annotations[:25],
        "exact_duplicates_count": dup_exact,
        "near_duplicates_count": dup_near,
        "category_distribution": dict(cat_counts),
        "quality_distribution": dict(qual_counts),
        "severity_distribution": dict(sev_counts),
        "resolution_distribution": dict(res_buckets),
        "split_distribution": split_counts,
        "class_imbalance_warnings": imbalance_warnings,
        "data_leakage_warnings": leakage_warnings,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "dataset_statistics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[dataset_statistics] raw={stats['total_raw_images']} verified={stats['verified_images_count']} "
        f"unverified={stats['unverified_images_count']} warnings={len(imbalance_warnings)} -> {out_path}"
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute dataset statistics.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    compute_statistics(cfg, ML_TRAINING_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
