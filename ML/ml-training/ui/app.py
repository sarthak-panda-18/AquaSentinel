"""Standalone local dataset management web UI for AquaSentinel (upload-only, no webcam)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

ML_TRAINING_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_TRAINING_ROOT / "scripts"))

from config_loader import load_config, resolve_path  # noqa: E402
from dataset_statistics import compute_statistics  # noqa: E402
from generate_annotations import LABEL_FIELDNAMES, sync_annotations  # noqa: E402


app = FastAPI(title="AquaSentinel Local Dataset Manager", version="1.0.0")


class AnnotationUpdate(BaseModel):
    image_path: str
    primary_label: str
    quality: str
    severity: str
    verified: str
    review_status: str
    incident_id: str = ""
    source: str = ""
    license: str = ""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AquaSentinel Dataset Manager</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 1.5rem; background: #f8f9fa; color: #212529; }
  .card { background: #fff; border: 1px solid #dee2e6; border-radius: 8px; padding: 1rem; margin-bottom: 1rem; }
  .row { display: flex; gap: 1rem; flex-wrap: wrap; align-items: center; }
  table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
  th, td { border: 1px solid #dee2e6; padding: 0.4rem; font-size: 0.88rem; }
  th { background: #e9ecef; text-align: left; }
  img.thumb { width: 72px; height: 72px; object-fit: cover; border-radius: 4px; }
  button { padding: 0.4rem 0.8rem; cursor: pointer; }
</style>
</head>
<body>
<h1>AquaSentinel Local Dataset Manager</h1>
<p>Upload-only dataset curation tool (separate from public AquaSentinel app).</p>

<div class="card">
  <h2>1. Upload Images</h2>
  <form id="uploadForm" class="row">
    <select id="uploadCat" name="category">
      <option value="pipeline_leakage">PIPELINE_LEAKAGE</option>
      <option value="tap_faucet_leakage">TAP_FAUCET_LEAKAGE</option>
      <option value="tank_leakage_overflow">TANK_LEAKAGE_OVERFLOW</option>
      <option value="waterlogging_flooding">WATERLOGGING_FLOODING</option>
      <option value="drainage_sewage_overflow">DRAINAGE_SEWAGE_OVERFLOW</option>
      <option value="water_wastage">WATER_WASTAGE</option>
      <option value="infrastructure_damage">INFRASTRUCTURE_DAMAGE</option>
      <option value="normal_water_scene">NORMAL_WATER_SCENE</option>
      <option value="unrelated">UNRELATED</option>
    </select>
    <input id="uploadFiles" type="file" name="files" multiple accept="image/jpeg,image/png,image/webp" />
    <button type="submit">Upload &amp; Sync</button>
  </form>
  <div id="uploadMsg" style="margin-top:0.5rem;font-size:0.9rem;"></div>
</div>

<div class="card">
  <h2>2. Dataset Statistics &amp; Duplicates</h2>
  <div class="row">
    <button onclick="loadStats()">Refresh Stats</button>
    <button onclick="loadFlagged()">Show Flagged / Unverified</button>
    <button onclick="loadAll()">Show All (first 50)</button>
    <a href="/api/export/labels.csv"><button type="button">Export labels.csv</button></a>
  </div>
  <pre id="statsBox" style="background:#f1f3f5;padding:0.75rem;border-radius:6px;overflow:auto;max-height:220px;"></pre>
</div>

<div class="card">
  <h2>3. Annotations Review</h2>
  <table>
    <thead><tr><th>Preview</th><th>Path</th><th>Label</th><th>Quality</th><th>Severity</th><th>Review</th><th>Verified</th><th>Action</th></tr></thead>
    <tbody id="annBody"></tbody>
  </table>
</div>

<script>
document.getElementById('uploadForm').onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append('category', document.getElementById('uploadCat').value);
  for (const f of document.getElementById('uploadFiles').files) fd.append('files', f);
  const res = await fetch('/api/upload', { method: 'POST', body: fd });
  const data = await res.json();
  document.getElementById('uploadMsg').textContent = JSON.stringify(data);
  loadStats();
  loadFlagged();
};

async function loadStats() {
  const [s, d] = await Promise.all([fetch('/api/statistics').then(r=>r.json()), fetch('/api/duplicates').then(r=>r.json())]);
  document.getElementById('statsBox').textContent = JSON.stringify({ statistics: s, duplicates_summary: { exact: d.exact_duplicate_count, near: d.near_duplicate_count } }, null, 2);
}

async function loadRows(flaggedOnly) {
  const rows = await fetch('/api/annotations?flagged=' + flaggedOnly).then(r=>r.json());
  const tb = document.getElementById('annBody');
  tb.innerHTML = '';
  for (const r of rows.slice(0, 50)) {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><img class="thumb" src="/api/image?path=${encodeURIComponent(r.image_path)}" /></td>
      <td>${r.image_path}</td>
      <td><input value="${r.primary_label}" data-f="primary_label" size="22"/></td>
      <td><input value="${r.quality}" data-f="quality" size="10"/></td>
      <td><input value="${r.severity}" data-f="severity" size="8"/></td>
      <td><input value="${r.review_status}" data-f="review_status" size="12"/></td>
      <td><input value="${r.verified}" data-f="verified" size="6"/></td>
      <td><button onclick="saveRow(this, '${r.image_path}')">Save</button></td>`;
    tb.appendChild(tr);
  }
}
function loadFlagged() { loadRows(true); }
function loadAll() { loadRows(false); }

async function saveRow(btn, path) {
  const tr = btn.closest('tr');
  const payload = { image_path: path };
  for (const inp of tr.querySelectorAll('input')) payload[inp.dataset.f] = inp.value;
  const res = await fetch('/api/annotations/update', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
  });
  if (res.ok) btn.textContent = 'Saved';
}
loadStats();
loadFlagged();
</script>
</body>
</html>"""


@app.post("/api/upload")
async def upload_images(category: str = Form(...), files: List[UploadFile] = File(...)):
    cfg = load_config()
    if category not in cfg["taxonomy"]["folder_to_category"]:
        raise HTTPException(status_code=400, detail=f"Invalid category folder: {category}")
    raw_dir = resolve_path(cfg["dataset"]["raw_dir"], ML_TRAINING_ROOT) / category
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        safe_name = Path(f.filename or "upload.jpg").name
        dst = raw_dir / safe_name
        dst.write_bytes(await f.read())
        saved.append(dst.relative_to(ML_TRAINING_ROOT).as_posix())
    summary = sync_annotations(cfg, ML_TRAINING_ROOT)
    return {"uploaded": saved, "annotations_summary": summary}


@app.get("/api/annotations")
def get_annotations(flagged: bool = False):
    cfg = load_config()
    labels_path = resolve_path(cfg["dataset"]["labels_file"], ML_TRAINING_ROOT)
    if not labels_path.is_file():
        return []
    with open(labels_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if flagged:
        rows = [
            r for r in rows
            if r.get("verified", "false").lower() != "true"
            or r.get("quality", "GOOD") != "GOOD"
            or r.get("review_status", "CONFIRMED") in {"UNCERTAIN", "NEEDS_REVIEW"}
        ]
    return rows


@app.post("/api/annotations/update")
def update_annotation(payload: AnnotationUpdate):
    cfg = load_config()
    labels_path = resolve_path(cfg["dataset"]["labels_file"], ML_TRAINING_ROOT)
    if not labels_path.is_file():
        raise HTTPException(status_code=404, detail="labels.csv not found")
    with open(labels_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    updated = False
    cat_to_rel = cfg["taxonomy"]["category_to_relevance"]
    for r in rows:
        if r["image_path"] == payload.image_path:
            r["primary_label"] = payload.primary_label
            if payload.primary_label in cat_to_rel:
                r["relevance"] = cat_to_rel[payload.primary_label]
            r["quality"] = payload.quality
            r["severity"] = payload.severity
            r["verified"] = payload.verified.lower()
            r["review_status"] = payload.review_status
            updated = True
            break
    if not updated:
        raise HTTPException(status_code=404, detail="Annotation row not found")
    with open(labels_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"status": "updated", "image_path": payload.image_path}


@app.get("/api/image")
def get_image(path: str):
    target = (ML_TRAINING_ROOT / path).resolve()
    if not str(target).startswith(str(ML_TRAINING_ROOT.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(target)


@app.get("/api/statistics")
def get_statistics():
    cfg = load_config()
    return compute_statistics(cfg, ML_TRAINING_ROOT)


@app.get("/api/duplicates")
def get_duplicates():
    cfg = load_config()
    dup_path = resolve_path(cfg["dataset"]["reports_dir"], ML_TRAINING_ROOT) / "duplicates_report.json"
    if not dup_path.is_file():
        return {"exact_duplicate_count": 0, "near_duplicate_count": 0}
    return json.loads(dup_path.read_text(encoding="utf-8"))


@app.get("/api/export/labels.csv")
def export_labels():
    cfg = load_config()
    labels_path = resolve_path(cfg["dataset"]["labels_file"], ML_TRAINING_ROOT)
    if not labels_path.is_file():
        raise HTTPException(status_code=404, detail="labels.csv not found")
    return FileResponse(labels_path, media_type="text/csv", filename="labels.csv")
