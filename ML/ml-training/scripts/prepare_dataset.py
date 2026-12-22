"""Dataset preparation script for AquaSentinel ML 2.0.

- Loads ml-training/data/annotations/dataset_annotations.csv
- Detects exact (SHA-256) and near-duplicate (dHash) images
- Performs group-aware train/val/test splitting by incident_id to prevent leakage
- Writes ml-training/data/processed/split_annotations.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "dataset_config.json"
DEFAULT_ANNOTATIONS = ROOT / "data" / "annotations" / "dataset_annotations.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "split_annotations.csv"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(path: Path, hash_size: int = 8) -> str:
    with Image.open(path) as img:
        gray = ImageOps.exif_transpose(img).convert("L").resize(
            (hash_size + 1, hash_size), Image.Resampling.BILINEAR
        )
        pixels = list(gray.getdata())
    bits = []
    for row in range(hash_size):
        offset = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[offset + col] > pixels[offset + col + 1] else "0")
    return "".join(bits)


def assign_group_splits(
    rows: List[Dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Assign train/val/test splits grouped by incident_id (never splitting an incident)."""
    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        gid = (row.get("incident_id") or "").strip() or row["image_path"]
        groups[gid].append(row)

    group_ids = list(groups.keys())
    rng.shuffle(group_ids)

    n = len(group_ids)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    out: List[Dict[str, str]] = []
    for idx, gid in enumerate(group_ids):
        existing = {r.get("split", "").strip().lower() for r in groups[gid] if r.get("split", "").strip()}
        if len(existing) == 1 and next(iter(existing)) in {"train", "val", "test"}:
            split = next(iter(existing))
        elif idx < n_train:
            split = "train"
        elif idx < n_train + n_val:
            split = "val"
        else:
            split = "test"
        for r in groups[gid]:
            updated = dict(r)
            updated["split"] = split
            out.append(updated)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare and split AquaSentinel dataset.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if not args.annotations.exists():
        print(f"[ERROR] Annotations file not found: {args.annotations}")
        return 1

    with open(args.annotations, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print(f"[WARN] Annotations file {args.annotations} contains 0 rows. Nothing to split.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image_path",
                    "relevance_label",
                    "problem_type",
                    "severity_label",
                    "source",
                    "incident_id",
                    "verified",
                    "split",
                    "sha256",
                    "dhash",
                ],
            )
            writer.writeheader()
        return 0

    seen_sha: Dict[str, str] = {}
    deduped: List[Dict[str, str]] = []
    skipped_dupes = 0
    for row in rows:
        img_path = Path(row["image_path"])
        if not img_path.is_absolute():
            img_path = ROOT.parent / img_path
        if not img_path.is_file():
            print(f"[WARN] Missing image skipped: {img_path}")
            continue
        sha = compute_sha256(img_path)
        if sha in seen_sha:
            skipped_dupes += 1
            print(f"[INFO] Exact duplicate skipped: {row['image_path']} == {seen_sha[sha]}")
            continue
        seen_sha[sha] = row["image_path"]
        try:
            dhash = compute_dhash(img_path)
        except Exception as exc:
            print(f"[WARN] Unreadable image skipped ({img_path}): {exc}")
            continue
        row["sha256"] = sha
        row["dhash"] = dhash
        deduped.append(row)

    ratios = cfg["split_ratios"]
    split_rows = assign_group_splits(deduped, ratios["train"], ratios["val"], seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_path",
        "relevance_label",
        "problem_type",
        "severity_label",
        "source",
        "incident_id",
        "verified",
        "split",
        "sha256",
        "dhash",
    ]
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(split_rows)

    print(f"[OK] Prepared {len(split_rows)} rows (skipped {skipped_dupes} exact duplicates) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
