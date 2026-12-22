"""Concurrent 12,000-image real-world dataset builder across all 9 categories
using Wikimedia Commons (deep category trees + search), Openverse, and Picsum CC0.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image


ML_TRAINING_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ML_TRAINING_ROOT / "dataset" / "raw"
USER_AGENT = "AquaSentinelDatasetBuilder/3.0 (https://github.com/sarthak-panda-18/AquaSentinel)"

CATEGORY_SPECS: List[Tuple[str, int, List[str], List[str]]] = [
    (
        "pipeline_leakage",
        2000,
        ["water pipe leak", "burst water pipe", "water main break", "leaking pipe", "broken water pipe", "water supply pipe"],
        ["Category:Water pipes", "Category:Leaks", "Category:Plumbing", "Category:Water mains", "Category:Water supply"],
    ),
    (
        "tap_faucet_leakage",
        800,
        ["leaking faucet", "dripping tap", "broken water tap", "water faucet", "outdoor water tap", "bathroom faucet", "kitchen tap", "water spigot"],
        ["Category:Faucets", "Category:Water taps", "Category:Standpipes", "Category:Drinking fountains", "Category:Plumbing fixtures"],
    ),
    (
        "tank_leakage_overflow",
        800,
        ["water tank overflow", "water tower leak", "overflowing water tank", "water storage tank", "dam overflow spillway", "reservoir overflow", "water tower"],
        ["Category:Water tanks", "Category:Water towers", "Category:Spillways", "Category:Cisterns", "Category:Reservoirs"],
    ),
    (
        "waterlogging_flooding",
        1200,
        ["flooded street", "urban flooding", "waterlogged road", "monsoon flooding", "flash flood", "flooded neighborhood", "street flood"],
        ["Category:Floods", "Category:Urban flooding", "Category:Flooded streets", "Category:Flash floods", "Category:Floods in India"],
    ),
    (
        "drainage_sewage_overflow",
        900,
        ["sewer overflow", "storm drain flooding", "blocked drain water", "manhole overflow", "open drain sewage", "stormwater drain", "wastewater"],
        ["Category:Sewers", "Category:Storm drains", "Category:Manholes", "Category:Drainage", "Category:Sewage", "Category:Water pollution"],
    ),
    (
        "water_wastage",
        800,
        ["open fire hydrant water", "broken sprinkler water", "lawn sprinkler waste", "water hose running", "irrigation sprinkler", "hydrant water"],
        ["Category:Fire hydrants", "Category:Sprinklers", "Category:Irrigation", "Category:Garden hoses"],
    ),
    (
        "infrastructure_damage",
        800,
        ["sinkhole water pipe", "damaged water main", "collapsed road water", "broken culvert", "washed out road", "road pothole water", "pipe excavation"],
        ["Category:Sinkholes", "Category:Culverts", "Category:Road damage", "Category:Potholes", "Category:Water damage"],
    ),
    (
        "normal_water_scene",
        2000,
        ["calm lake", "river water landscape", "swimming pool", "ocean waves beach", "park fountain", "waterfall forest", "mountain stream", "pond reflection"],
        ["Category:Lakes", "Category:Rivers", "Category:Swimming pools", "Category:Fountains", "Category:Waterfalls", "Category:Ponds", "Category:Oceans"],
    ),
    (
        "unrelated",
        2700,
        ["dashboard screenshot", "website interface screenshot", "bar chart graph", "group of people portrait", "city street cars", "dog portrait", "cat portrait", "plate of food", "mountain landscape", "office interior", "building facade"],
        ["Category:Screenshots", "Category:Bar charts", "Category:Diagrams", "Category:Automobiles", "Category:Dogs", "Category:Cats", "Category:Food", "Category:Office buildings", "Category:Portraits", "Category:Furniture"],
    ),
]


def http_get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_wikimedia_category_urls(category: str, max_pages: int = 15) -> List[Tuple[str, str]]:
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
        try:
            data = http_get_json("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params))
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


def fetch_wikimedia_urls(query: str, max_pages: int = 12) -> List[Tuple[str, str]]:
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
        try:
            data = http_get_json("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params))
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


def fetch_picsum_urls(start_page: int = 16, end_page: int = 30) -> List[Tuple[str, str]]:
    urls: List[Tuple[str, str]] = []
    for page in range(start_page, end_page + 1):
        try:
            items = http_get_json(f"https://picsum.photos/v2/list?page={page}&limit=100")
        except Exception:
            break
        if not items:
            break
        for it in items:
            urls.append(("picsum", f"https://picsum.photos/id/{it['id']}/400/300"))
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
    seen_sha: set[str] = set()
    sha_lock = threading.Lock()
    for p in RAW_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            seen_sha.add(hashlib.sha256(p.read_bytes()).hexdigest())

    grand_total = len(seen_sha)
    print(f"[init] Existing unique images in raw/: {grand_total}", flush=True)

    for folder, target, queries, categories in CATEGORY_SPECS:
        cat_dir = RAW_DIR / folder
        cat_dir.mkdir(parents=True, exist_ok=True)
        existing = sum(1 for p in cat_dir.glob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if existing >= target:
            print(f"[skip] {folder}: {existing}/{target}", flush=True)
            continue

        candidates: List[Tuple[str, str]] = []
        seen_urls: set[str] = set()

        if folder == "unrelated":
            for src_name, u in fetch_picsum_urls(16, 30):
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidates.append((src_name, u))

        for cat in categories:
            for src_name, u in fetch_wikimedia_category_urls(cat, max_pages=15):
                if u not in seen_urls:
                    seen_urls.add(u)
                    candidates.append((src_name, u))
            if len(candidates) >= (target - existing) * 3:
                break

        if len(candidates) < (target - existing) * 3:
            for q in queries:
                for src_name, u in fetch_wikimedia_urls(q, max_pages=12):
                    if u not in seen_urls:
                        seen_urls.add(u)
                        candidates.append((src_name, u))
                if len(candidates) >= (target - existing) * 3:
                    break

        needed = target - existing
        added = 0
        with ThreadPoolExecutor(max_workers=24) as pool:
            futures = {pool.submit(download_and_validate, u): src_name for src_name, u in candidates}
            for fut in as_completed(futures):
                if added >= needed:
                    break
                src_name = futures[fut]
                try:
                    res = fut.result()
                except Exception:
                    continue
                if res is None:
                    continue
                raw, ext = res
                sha = hashlib.sha256(raw).hexdigest()
                with sha_lock:
                    if sha in seen_sha or added >= needed:
                        continue
                    seen_sha.add(sha)
                    idx = existing + added + 1
                    (cat_dir / f"{folder}_{src_name}_{idx:05d}_{sha[:8]}{ext}").write_bytes(raw)
                    added += 1
                    grand_total += 1

        print(f"[OK] {folder}: total={existing + added} (target={target}, added={added})", flush=True)

    print(f"[DONE] Total unique images in ml-training/dataset/raw/: {grand_total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
