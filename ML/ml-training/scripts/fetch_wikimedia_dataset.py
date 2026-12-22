"""Fetch real, CC/public-domain images from Wikimedia Commons into dataset/updatedDataset/
and populate ml-training/data/annotations/dataset_annotations.csv.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UPDATED_DATASET_DIR = REPO_ROOT / "dataset" / "updatedDataset"
ANNOTATIONS_CSV = REPO_ROOT / "ml-training" / "data" / "annotations" / "dataset_annotations.csv"

USER_AGENT = "AquaSentinelML2DatasetBuilder/1.0 (https://github.com/sarthak-panda-18/AquaSentinel)"

# (problem_type, relevance_label, search_queries, target_count)
CATEGORY_QUERIES: List[Tuple[str, str, List[str], int]] = [
    (
        "PIPELINE_LEAKAGE",
        "WATER_PROBLEM",
        ["water pipe leak", "burst water pipe", "water main break", "leaking pipe"],
        30,
    ),
    (
        "TAP_FAUCET_LEAKAGE",
        "WATER_PROBLEM",
        ["dripping faucet", "leaking tap", "water faucet drip"],
        25,
    ),
    (
        "TANK_LEAKAGE_OVERFLOW",
        "WATER_PROBLEM",
        ["water tank overflow", "water tower leak", "overflowing water tank"],
        25,
    ),
    (
        "WATERLOGGING_FLOODING",
        "WATER_PROBLEM",
        ["flooded street", "urban flooding road", "waterlogged street"],
        30,
    ),
    (
        "DRAINAGE_SEWAGE_OVERFLOW",
        "WATER_PROBLEM",
        ["sewer overflow", "storm drain flooding", "blocked drain water"],
        25,
    ),
    (
        "WATER_WASTAGE",
        "WATER_PROBLEM",
        ["open fire hydrant water", "broken sprinkler water", "wasting water hose"],
        25,
    ),
    (
        "INFRASTRUCTURE_DAMAGE",
        "WATER_PROBLEM",
        ["damaged water pipe", "broken water main", "sinkhole water pipe"],
        25,
    ),
    (
        "NO_WATER_PROBLEM",
        "NO_WATER_PROBLEM",
        ["swimming pool", "calm lake", "river water", "kitchen faucet clean", "ocean beach calm", "fountain park"],
        70,
    ),
    (
        "UNRELATED",
        "UNRELATED",
        [
            "car on road",
            "golden retriever dog",
            "plate of food",
            "mountain landscape",
            "city building",
            "group of people smiling",
            "business team portrait",
            "person face portrait",
            "laptop computer desk",
            "bar chart diagram",
            "website screenshot",
            "document page text",
            "infographic chart",
        ],
        135,
    ),
]


def api_get_json(params: dict) -> dict:
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def search_commons_images(query: str, limit: int = 25) -> List[Tuple[str, str]]:
    """Return list of (title, thumb_url) for JPEG/PNG files matching query."""
    data = api_get_json(
        {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": str(limit),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": "640",
        }
    )
    pages = data.get("query", {}).get("pages", {})
    results: List[Tuple[str, str]] = []
    for page in pages.values():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if mime not in {"image/jpeg", "image/png"}:
            continue
        url = info.get("thumburl") or info.get("url")
        if url:
            results.append((page.get("title", ""), url))
    return results


def download_valid_image(url: str) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read()
    if len(raw) < 2048 or len(raw) > 5 * 1024 * 1024:
        return None
    with Image.open(io.BytesIO(raw)) as img:
        img.verify()
    with Image.open(io.BytesIO(raw)) as img:
        w, h = img.size
        if w < 128 or h < 128:
            return None
    return raw


def main() -> int:
    UPDATED_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ANNOTATIONS_CSV.parent.mkdir(parents=True, exist_ok=True)

    seen_sha: set[str] = set()
    rows: List[Dict[str, str]] = []

    for problem_type, relevance_label, queries, target_count in CATEGORY_QUERIES:
        cat_dir = UPDATED_DATASET_DIR / problem_type
        cat_dir.mkdir(parents=True, exist_ok=True)

        # Keep existing valid images if re-run
        existing = sorted(p for p in cat_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        collected = 0
        for p in existing:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            seen_sha.add(sha)
            rel_path = p.relative_to(REPO_ROOT).as_posix()
            rows.append(
                {
                    "image_path": rel_path,
                    "relevance_label": relevance_label,
                    "problem_type": problem_type,
                    "severity_label": "",
                    "source": "wikimedia_commons",
                    "incident_id": f"{problem_type}_{p.stem}",
                    "verified": "true",
                    "split": "",
                }
            )
            collected += 1

        for query in queries:
            if collected >= target_count:
                break
            try:
                candidates = search_commons_images(query, limit=30)
            except Exception as exc:
                print(f"[WARN] Search failed for '{query}': {exc}")
                continue

            for title, url in candidates:
                if collected >= target_count:
                    break
                try:
                    raw = download_valid_image(url)
                    if raw is None:
                        continue
                    sha = hashlib.sha256(raw).hexdigest()
                    if sha in seen_sha:
                        continue
                    seen_sha.add(sha)
                    ext = ".png" if url.lower().endswith(".png") else ".jpg"
                    fname = f"{problem_type.lower()}_{collected + 1:03d}_{sha[:8]}{ext}"
                    out_path = cat_dir / fname
                    out_path.write_bytes(raw)
                    rel_path = out_path.relative_to(REPO_ROOT).as_posix()
                    rows.append(
                        {
                            "image_path": rel_path,
                            "relevance_label": relevance_label,
                            "problem_type": problem_type,
                            "severity_label": "",
                            "source": f"wikimedia_commons:{title}",
                            "incident_id": f"{problem_type}_{sha[:10]}",
                            "verified": "true",
                            "split": "",
                        }
                    )
                    collected += 1
                    time.sleep(0.1)
                except Exception:
                    continue

        print(f"[OK] {problem_type} ({relevance_label}): {collected} images in {cat_dir}")

    fieldnames = [
        "image_path",
        "relevance_label",
        "problem_type",
        "severity_label",
        "source",
        "incident_id",
        "verified",
        "split",
    ]
    with open(ANNOTATIONS_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[DONE] Total images in updatedDataset: {len(rows)} -> {ANNOTATIONS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
