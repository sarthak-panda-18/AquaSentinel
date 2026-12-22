"""Annotation discovery, generation, and taxonomy validation for labels.csv."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path


LABEL_FIELDNAMES = [
    "image_path",
    "primary_label",
    "relevance",
    "quality",
    "severity",
    "verified",
    "incident_id",
    "source",
    "license",
    "collection_date",
    "review_status",
]


def load_quality_lookup(reports_dir: Path) -> Dict[str, str]:
    val_report = reports_dir / "validation_report.json"
    if not val_report.is_file():
        return {}
    with open(val_report, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {rec["path"]: rec.get("quality", "GOOD") for rec in data.get("valid_images", [])}


def validate_rows(rows: List[Dict[str, str]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    tax = cfg["taxonomy"]
    valid_cats = set(tax["primary_categories"])
    valid_rel = set(tax["relevance_values"])
    valid_qual = set(tax["quality_values"])
    valid_sev = set(tax["severity_values"])
    cat_to_rel = tax["category_to_relevance"]

    errors: List[Dict[str, Any]] = []
    unverified_count = 0
    uncertain_count = 0

    for idx, r in enumerate(rows, start=1):
        row_errs: List[str] = []
        cat = (r.get("primary_label") or "").strip()
        rel = (r.get("relevance") or "").strip()
        qual = (r.get("quality") or "").strip()
        sev = (r.get("severity") or "").strip()
        ver = (r.get("verified") or "").strip().lower()
        rev = (r.get("review_status") or "CONFIRMED").strip()

        if not cat or cat not in valid_cats:
            row_errs.append(f"invalid_primary_label:{cat}")
        if not rel or rel not in valid_rel:
            row_errs.append(f"invalid_relevance:{rel}")
        elif cat in cat_to_rel and cat_to_rel[cat] != rel:
            row_errs.append(f"mismatched_category_relevance:{cat}!={rel}")
        if not qual or qual not in valid_qual:
            row_errs.append(f"invalid_quality:{qual}")
        if not sev or sev not in valid_sev:
            row_errs.append(f"invalid_severity:{sev}")
        if ver not in {"true", "false"}:
            row_errs.append(f"invalid_verified:{ver}")
        if ver == "false":
            unverified_count += 1
        if rev == "UNCERTAIN":
            uncertain_count += 1
        if row_errs:
            errors.append({"row": idx, "image_path": r.get("image_path"), "errors": row_errs})

    return {
        "total_rows": len(rows),
        "error_count": len(errors),
        "unverified_count": unverified_count,
        "uncertain_count": uncertain_count,
        "errors": errors,
    }


def sync_annotations(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT) -> Dict[str, Any]:
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], base_dir)
    labels_path = resolve_path(cfg["dataset"]["labels_file"], base_dir)
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    exts = {e.lower() for e in cfg["validation"]["supported_extensions"]}
    folder_to_cat = cfg["taxonomy"]["folder_to_category"]
    cat_to_rel = cfg["taxonomy"]["category_to_relevance"]

    existing_rows: List[Dict[str, str]] = []
    seen_paths = set()
    if labels_path.is_file():
        with open(labels_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                seen_paths.add(row["image_path"])

    quality_lookup = load_quality_lookup(reports_dir)
    today = date.today().isoformat()
    added = 0

    for folder_name, category in folder_to_cat.items():
        folder = raw_dir / folder_name
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            rel_path = p.relative_to(base_dir).as_posix()
            if rel_path in seen_paths:
                continue
            qual = quality_lookup.get(rel_path, "GOOD")
            rel_label = cat_to_rel[category]
            sev = "NONE" if rel_label in {"NORMAL_WATER", "UNRELATED"} else "UNKNOWN"
            rev_status = "NEEDS_REVIEW" if qual != "GOOD" else "CONFIRMED"
            existing_rows.append(
                {
                    "image_path": rel_path,
                    "primary_label": category,
                    "relevance": rel_label,
                    "quality": qual,
                    "severity": sev,
                    "verified": "false",
                    "incident_id": f"{folder_name}_{p.stem}",
                    "source": "local_raw_folder",
                    "license": "UNSPECIFIED",
                    "collection_date": today,
                    "review_status": rev_status,
                }
            )
            seen_paths.add(rel_path)
            added += 1

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for r in existing_rows:
            writer.writerow({k: r.get(k, "") for k in LABEL_FIELDNAMES})

    val_summary = validate_rows(existing_rows, cfg)
    val_summary["newly_added"] = added
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_report = reports_dir / "annotation_validation_report.json"
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(val_summary, f, indent=2)

    print(
        f"[generate_annotations] total={len(existing_rows)} added={added} "
        f"errors={val_summary['error_count']} unverified={val_summary['unverified_count']} -> {labels_path}"
    )
    return val_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and validate annotations/labels.csv.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    sync_annotations(cfg, ML_TRAINING_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
