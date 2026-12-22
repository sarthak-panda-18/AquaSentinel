"""Concurrent real-world dataset builder (~7.6k–8,000 images across 9 categories)
using Wikimedia Commons (search + categorymembers) and Openverse public APIs.

Saves validated, SHA-256 deduplicated images into ml-training/dataset/raw/<folder>/.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image


ML_TRAINING_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ML_TRAINING_ROOT / "dataset" / "raw"
USER_AGENT = "AquaSentinelDatasetBuilder/2.1 (https://github.com/sarthak-panda-18/AquaSentinel)"

# (folder_name, target_count, search_queries, wikimedia_categories)
CATEGORY_SPECS: List[Tuple[str, int, List[str], List[str]]] = [
    (
        "pipeline_leakage",
        700,
        [
            "water pipe leak", "burst water pipe", "water main break", "leaking pipe",
            "broken water pipe", "pipe leak spray", "underground water leak",
            "corroded pipe leak", "municipal water leak", "plumbing pipe leak",
            "water pipeline", "broken pipe", "leaking water main", "pipe burst",
        ],
        ["Category:Water pipes", "Category:Leaks", "Category:Plumbing", "Category:Water mains"],
    ),
    (
        "tap_faucet_leakage",
        600,
        [
            "leaking faucet", "dripping tap", "broken water tap", "leaking tap water",
            "dripping faucet sink", "public water tap leak", "rusty leaking faucet",
            "water faucet", "outdoor water tap", "drinking water tap", "standpipe tap",
            "bathroom faucet", "kitchen tap", "water spigot",
        ],
        ["Category:Faucets", "Category:Water taps", "Category:Standpipes", "Category:Drinking fountains"],
    ),
    (
        "tank_leakage_overflow",
        600,
        [
            "water tank overflow", "water tower leak", "overflowing water tank",
            "leaking water tank", "storage tank water leak", "rooftop water tank",
            "dam overflow spillway", "reservoir overflow", "water storage tank",
            "overhead water tank", "cistern water", "water tower",
        ],
        ["Category:Water tanks", "Category:Water towers", "Category:Spillways", "Category:Cisterns"],
    ),
    (
        "waterlogging_flooding",
        800,
        [
            "flooded street", "urban flooding", "waterlogged road", "street flood water",
            "monsoon flooding street", "flooded road cars", "flash flood street",
            "flooded sidewalk", "heavy rain street flood", "city flood",
            "street flooding", "flooded neighborhood", "flood water road",
        ],
        ["Category:Floods", "Category:Urban flooding", "Category:Flooded streets", "Category:Flash floods"],
    ),
    (
        "drainage_sewage_overflow",
        700,
        [
            "sewer overflow", "storm drain flooding", "blocked drain water",
            "manhole overflow", "open drain sewage", "clogged storm drain",
            "sewage water street", "drainage overflow", "flooded gutter drain",
            "storm drain street", "sewer manhole water", "open drainage ditch",
            "stormwater drain", "wastewater", "sewage treatment",
        ],
        ["Category:Sewers", "Category:Storm drains", "Category:Manholes", "Category:Drainage"],
    ),
    (
        "water_wastage",
        600,
        [
            "open fire hydrant water", "broken sprinkler water", "lawn sprinkler waste",
            "water hose running", "car wash water runoff", "hydrant gushing water",
            "sprinkler spraying street", "water wasting pipe", "garden hose water",
            "open hydrant", "irrigation sprinkler", "lawn watering",
        ],
        ["Category:Fire hydrants", "Category:Sprinklers", "Category:Irrigation", "Category:Garden hoses"],
    ),
    (
        "infrastructure_damage",
        600,
        [
            "sinkhole water pipe", "damaged water main", "collapsed road water",
            "broken culvert water", "damaged drainage pipe", "washed out road",
            "broken concrete drain", "damaged canal wall", "pipe excavation repair",
            "sinkhole street", "road collapse water", "broken water valve", "water main repair",
            "pothole water", "damaged bridge water", "broken pavement water",
        ],
        ["Category:Sinkholes", "Category:Culverts", "Category:Road damage", "Category:Potholes"],
    ),
    (
        "normal_water_scene",
        1400,
        [
            "calm lake", "river water landscape", "swimming pool", "ocean waves beach",
            "park fountain", "waterfall forest", "rain puddle road", "clean kitchen sink",
            "waterfall nature", "canal boat water", "harbor water", "pond reflection",
            "mountain stream", "reservoir lake", "indoor swimming pool",
        ],
        ["Category:Lakes", "Category:Rivers", "Category:Swimming pools", "Category:Fountains", "Category:Waterfalls"],
    ),
    (
        "unrelated",
        2000,
        [
            "dashboard screenshot", "website interface screenshot", "bar chart graph",
            "infographic diagram", "text document page", "laptop computer screen",
            "group of people portrait", "person smiling portrait", "city street cars",
            "highway traffic", "dog portrait", "cat portrait", "plate of food",
            "mountain landscape", "forest trees", "office interior", "building facade",
            "bicycle parked", "train station", "mobile app screenshot", "spreadsheet table",
        ],
        [
            "Category:Screenshots", "Category:Bar charts", "Category:Diagrams",
            "Category:Automobiles", "Category:Dogs", "Category:Cats",
            "Category:Food", "Category:Office buildings", "Category:Portraits",
        ],
    ),
]


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_wikimedia_urls(query: str, max_pages: int = 10) -> List[Tuple[str, str]]:
    urls: List[Tuple[str, str]] = []
    offset = 0
    for _ in range(max_pages):
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": f"{query} filetype:bitmap",
            "gsrlimit": "50",
            "gsroffset": str(offset),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "512",
        }
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            data = http_get_json(url)
        except Exception:
            break
        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break
        for page in pages.values():
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            img_url = info.get("thumburl") or info.get("url")
            if img_url:
                urls.append(("wikimedia", img_url))
        if "continue" not in data:
            break
        offset += 50
    return urls


def fetch_wikimedia_category_urls(category: str, max_pages: int = 6) -> List[Tuple[str, str]]:
    urls: List[Tuple[str, str]] = []
    gcmcontinue = ""
    for _ in range(max_pages):
        params = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": "50",
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": "512",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
        try:
            data = http_get_json(url)
        except Exception:
            break
        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break
        for page in pages.values():
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            if info.get("mime") not in {"image/jpeg", "image/png", "image/webp"}:
                continue
            img_url = info.get("thumburl") or info.get("url")
            if img_url:
                urls.append(("wikicat", img_url))
        cont = data.get("continue", {}).get("gcmcontinue")
        if not cont:
            break
        gcmcontinue = cont
    return urls


def fetch_openverse_urls(query: str, max_pages: int = 5) -> List[Tuple[str, str]]:
    urls: List[Tuple[str, str]] = []
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({"q": query, "page_size": "20", "page": str(page)})
        url = f"https://api.openverse.org/v1/images/?{params}"
        try:
            data = http_get_json(url)
        except Exception:
            break
        results = data.get("results", [])
        if not results:
            break
        for item in results:
            img_url = item.get("thumbnail") or item.get("url")
            if img_url:
                urls.append(("openverse", img_url))
        if page >= int(data.get("page_count", 1)):
            break
        time.sleep(0.05)
    return urls


def download_and_validate(url: str) -> Optional[Tuple[bytes, str]]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = resp.read()
    if len(raw) < 2048 or len(raw) > 8 * 1024 * 1024:
        return None
    with Image.open(io.BytesIO(raw)) as img:
        fmt = (img.format or "").upper()
        if fmt not in {"JPEG", "PNG", "WEBP"}:
            return None
        img.verify()
    with Image.open(io.BytesIO(raw)) as img:
        w, h = img.size
        if w < 128 or h < 128:
            return None
    ext = ".png" if fmt == "PNG" else (".webp" if fmt == "WEBP" else ".jpg")
    return raw, ext


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ~8k real-world dataset into ml-training/dataset/raw/.")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()

    seen_sha: set[str] = set()
    sha_lock = threading.Lock()

    for p in RAW_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            seen_sha.add(hashlib.sha256(p.read_bytes()).hexdigest())

    grand_total = len(seen_sha)
    print(f"[init] Existing unique images in raw/: {grand_total}", flush=True)

    for folder, base_target, queries, categories in CATEGORY_SPECS:
        target = int(round(base_target * args.scale))
        cat_dir = RAW_DIR / folder
        cat_dir.mkdir(parents=True, exist_ok=True)
        existing_count = sum(
            1 for p in cat_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if existing_count >= target:
            print(f"[skip] {folder}: already has {existing_count}/{target}", flush=True)
            continue

        candidates: List[Tuple[str, str]] = []
        seen_urls: set[str] = set()
        for cat in categories:
            for src_name, u in fetch_wikimedia_category_urls(cat, max_pages=6):
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidates.append((src_name, u))
            if len(candidates) >= (target - existing_count) * 3:
                break

        if len(candidates) < (target - existing_count) * 3:
            for q in queries:
                for src_name, u in fetch_wikimedia_urls(q, max_pages=10) + fetch_openverse_urls(q, max_pages=5):
                    if u not in seen_urls:
                        seen_urls.add(u)
                        candidates.append((src_name, u))
                if len(candidates) >= (target - existing_count) * 3:
                    break

        needed = target - existing_count
        added = 0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download_and_validate, u): (src_name, u) for src_name, u in candidates}
            for fut in as_completed(futures):
                if added >= needed:
                    break
                src_name, _ = futures[fut]
                try:
                    res = fut.result()
                except Exception:
                    continue
                if res is None:
                    continue
                raw, ext = res
                sha = hashlib.sha256(raw).hexdigest()
                with sha_lock:
                    if sha in seen_sha:
                        continue
                    seen_sha.add(sha)
                    idx = existing_count + added + 1
                    fname = f"{folder}_{src_name}_{idx:04d}_{sha[:8]}{ext}"
                    (cat_dir / fname).write_bytes(raw)
                    added += 1
                    grand_total += 1

        print(f"[OK] {folder}: total={existing_count + added} (target={target}, added={added})", flush=True)

    print(f"[DONE] Total unique images in ml-training/dataset/raw/: {grand_total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
