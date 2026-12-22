"""Fetch diverse everyday CC0 UNRELATED images from Picsum into dataset/raw/unrelated/."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "dataset" / "raw"
    out_dir = raw_dir / "unrelated"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in raw_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    }
    lock = threading.Lock()
    existing = sum(1 for p in out_dir.glob("*") if p.is_file())
    target = 2000
    needed = max(0, target - existing)
    print(f"unrelated existing={existing}, needed={needed}", flush=True)

    urls = []
    for page in range(1, 16):
        req = urllib.request.Request(
            f"https://picsum.photos/v2/list?page={page}&limit=100",
            headers={"User-Agent": "AquaSentinel/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            items = json.loads(r.read().decode("utf-8"))
        for it in items:
            pid = it["id"]
            urls.append((pid, f"https://picsum.photos/id/{pid}/400/300"))

    added = 0

    def dl(item):
        pid, u = item
        req = urllib.request.Request(u, headers={"User-Agent": "AquaSentinel/1.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        return pid, raw

    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = [pool.submit(dl, it) for it in urls]
        for f in as_completed(futs):
            if added >= needed:
                break
            try:
                pid, raw = f.result()
            except Exception:
                continue
            sha = hashlib.sha256(raw).hexdigest()
            with lock:
                if sha in seen or added >= needed:
                    continue
                seen.add(sha)
                (out_dir / f"unrelated_picsum_{pid}_{sha[:8]}.jpg").write_bytes(raw)
                added += 1

    print(f"Added {added} unrelated images; total unrelated={existing + added}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
