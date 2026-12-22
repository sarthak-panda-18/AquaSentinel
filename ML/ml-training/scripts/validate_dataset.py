"""Dataset validation and class-imbalance / leakage audit script."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "dataset_config.json"
DEFAULT_ANNOTATIONS = ROOT / "data" / "annotations" / "dataset_annotations.csv"
DEFAULT_REPORT_JSON = ROOT / "reports" / "dataset_validation_report.json"
DEFAULT_REPORT_MD = ROOT / "reports" / "dataset_validation_report.md"


def check_image(path: Path, cfg: dict) -> List[str]:
    issues: List[str] = []
    if not path.is_file():
        return ["missing_file"]
    if path.stat().st_size > cfg["max_file_size_bytes"]:
        issues.append("oversized_file")
    if path.suffix.lower() not in cfg["allowed_extensions"]:
        issues.append(f"unsupported_extension:{path.suffix.lower()}")
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            if w < cfg["min_image_width"] or h < cfg["min_image_height"]:
                issues.append(f"too_small:{w}x{h}")
            gray = np.asarray(img.convert("L"), dtype=np.float32)
            if float(gray.mean()) < 18.0:
                issues.append("too_dark")
    except Exception as exc:
        issues.append(f"corrupted_image:{type(exc).__name__}")
    return issues


def validate(annotations_path: Path, config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    rows: List[Dict[str, str]] = []
    if annotations_path.exists():
        with open(annotations_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    valid_relevance = set(cfg["relevance_classes"])
    valid_problems = set(cfg["problem_classes"])
    min_prod = cfg["min_samples_per_class_for_production"]

    relevance_counts: Counter = Counter()
    problem_counts: Counter = Counter()
    split_counts: Counter = Counter()
    incident_splits: Dict[str, set] = defaultdict(set)
    row_errors: List[dict] = []

    for idx, row in enumerate(rows, start=1):
        errs: List[str] = []
        rel = (row.get("relevance_label") or "").strip()
        prob = (row.get("problem_type") or "").strip()
        split = (row.get("split") or "").strip().lower()
        inc = (row.get("incident_id") or "").strip()

        if rel not in valid_relevance:
            errs.append(f"invalid_relevance_label:{rel}")
        else:
            relevance_counts[rel] += 1

        if prob not in valid_problems:
            errs.append(f"invalid_problem_type:{prob}")
        else:
            problem_counts[prob] += 1

        if split:
            split_counts[split] += 1
            if inc:
                incident_splits[inc].add(split)

        img_path = Path(row.get("image_path", ""))
        if not img_path.is_absolute():
            img_path = ROOT.parent / img_path
        errs.extend(check_image(img_path, cfg))

        if errs:
            row_errors.append({"row": idx, "image_path": row.get("image_path"), "errors": errs})

    leakage_incidents = [inc for inc, splits in incident_splits.items() if len(splits) > 1]
    underrepresented_problems = {
        cls: problem_counts.get(cls, 0)
        for cls in cfg["trainable_problem_classes"]
        if problem_counts.get(cls, 0) < min_prod
    }
    underrepresented_relevance = {
        cls: relevance_counts.get(cls, 0)
        for cls in cfg["relevance_classes"]
        if relevance_counts.get(cls, 0) < min_prod
    }

    production_ready = (
        len(rows) > 0
        and len(row_errors) == 0
        and len(leakage_incidents) == 0
        and len(underrepresented_problems) == 0
        and len(underrepresented_relevance) == 0
    )

    return {
        "annotations_file": str(annotations_path),
        "total_rows": len(rows),
        "valid_rows": len(rows) - len(row_errors),
        "error_count": len(row_errors),
        "row_errors": row_errors[:50],
        "relevance_distribution": dict(relevance_counts),
        "problem_distribution": dict(problem_counts),
        "split_distribution": dict(split_counts),
        "group_leakage_incidents": leakage_incidents,
        "min_samples_per_class_for_production": min_prod,
        "underrepresented_relevance_classes": underrepresented_relevance,
        "underrepresented_problem_classes": underrepresented_problems,
        "production_ready": production_ready,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate AquaSentinel ML 2.0 dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD)
    args = parser.parse_args()

    report = validate(args.annotations, args.config)

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Dataset Validation Report",
        "",
        f"- **Total rows:** {report['total_rows']}",
        f"- **Valid rows:** {report['valid_rows']}",
        f"- **Row errors:** {report['error_count']}",
        f"- **Group leakage incidents:** {len(report['group_leakage_incidents'])}",
        f"- **Production ready:** `{report['production_ready']}`",
        "",
        "## Underrepresented Relevance Classes (< " + str(report["min_samples_per_class_for_production"]) + " samples)",
        "",
    ]
    for cls, count in report["underrepresented_relevance_classes"].items():
        md_lines.append(f"- `{cls}`: {count}")
    md_lines += [
        "",
        "## Underrepresented Problem Classes (< " + str(report["min_samples_per_class_for_production"]) + " samples)",
        "",
    ]
    for cls, count in report["underrepresented_problem_classes"].items():
        md_lines.append(f"- `{cls}`: {count}")

    with open(args.report_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"[OK] Validation report written to {args.report_json} and {args.report_md}")
    print(f"     total_rows={report['total_rows']}, production_ready={report['production_ready']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
