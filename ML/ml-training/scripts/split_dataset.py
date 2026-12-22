"""Stratified, incident-grouped dataset splitting (train/validation/test) without leakage."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


def split_dataset(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT) -> Dict[str, Any]:
    labels_path = resolve_path(cfg["dataset"]["labels_file"], base_dir)
    splits_dir = resolve_path(cfg["dataset"]["splits_dir"], base_dir)
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    sp_cfg = cfg["splitting"]

    train_ratio = float(sp_cfg["train_ratio"])
    val_ratio = float(sp_cfg["validation_ratio"])
    seed = int(sp_cfg["random_seed"])
    min_warn = int(sp_cfg["min_samples_per_class_warning"])
    copy_files = bool(sp_cfg.get("copy_files_to_splits", True))

    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with open(labels_path, "r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    eligible = [r for r in all_rows if (r.get("review_status") or "CONFIRMED").strip() != "UNCERTAIN"]
    rng = random.Random(seed)

    # Group by (primary_label, incident_id) so an incident never leaks across splits
    # and stratification by primary_label is preserved.
    by_cat_groups: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in eligible:
        cat = r["primary_label"].strip()
        inc = (r.get("incident_id") or "").strip() or r["image_path"]
        by_cat_groups[cat][inc].append(r)

    manifest_rows: List[Dict[str, str]] = []
    split_dist: Dict[str, Counter] = {"train": Counter(), "validation": Counter(), "test": Counter()}
    incident_splits: Dict[str, set] = defaultdict(set)

    if copy_files:
        for split_name in ("train", "validation", "test"):
            target_sub = splits_dir / split_name
            if target_sub.exists():
                shutil.rmtree(target_sub)
            target_sub.mkdir(parents=True, exist_ok=True)

    for cat, inc_map in sorted(by_cat_groups.items()):
        group_ids = list(inc_map.keys())
        rng.shuffle(group_ids)
        n = len(group_ids)
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else n
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_val = max(1, n - n_train - 1)

        for idx, gid in enumerate(group_ids):
            if idx < n_train:
                split_name = "train"
            elif idx < n_train + n_val:
                split_name = "validation"
            else:
                split_name = "test"

            for r in inc_map[gid]:
                src = base_dir / r["image_path"]
                if not src.is_file():
                    continue
                split_rel = f"dataset/splits/{split_name}/{cat.lower()}/{src.name}"
                if copy_files:
                    dst = base_dir / split_rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                row_copy = dict(r)
                row_copy["split"] = split_name
                row_copy["split_path"] = split_rel
                manifest_rows.append(row_copy)
                split_dist[split_name][cat] += 1
                incident_splits[gid].add(split_name)

    splits_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv = splits_dir / "splits_manifest.csv"
    fieldnames = list(manifest_rows[0].keys()) if manifest_rows else ["image_path", "primary_label", "split", "split_path"]
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    total_per_cat = Counter()
    for s in split_dist.values():
        total_per_cat.update(s)

    insufficient = {
        cat: total_per_cat.get(cat, 0)
        for cat in cfg["taxonomy"]["primary_categories"]
        if total_per_cat.get(cat, 0) < min_warn
    }
    leakage = [inc for inc, s in incident_splits.items() if len(s) > 1]

    report = {
        "total_split_images": len(manifest_rows),
        "excluded_uncertain": len(all_rows) - len(eligible),
        "random_seed": seed,
        "split_counts": {k: sum(v.values()) for k, v in split_dist.items()},
        "per_split_category_distribution": {k: dict(v) for k, v in split_dist.items()},
        "insufficient_categories": insufficient,
        "incident_leakage_count": len(leakage),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_report = reports_dir / "split_report.json"
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"[split_dataset] total={len(manifest_rows)} train={report['split_counts']['train']} "
        f"val={report['split_counts']['validation']} test={report['split_counts']['test']} "
        f"leakage={len(leakage)} -> {out_report}"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Split dataset into train/validation/test.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    split_dataset(cfg, ML_TRAINING_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
