"""Generate self-contained HTML and JSON dataset reports with SVG charts."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, Dict

from config_loader import ML_TRAINING_ROOT, load_config, resolve_path
from dataset_statistics import compute_statistics


def render_bar_chart_svg(title: str, data: Dict[str, int], color: str = "#0d6efd") -> str:
    if not data:
        return f"<p><em>No data available for {html.escape(title)}.</em></p>"
    max_val = max(data.values()) or 1
    row_h = 28
    label_w = 230
    bar_max_w = 340
    height = len(data) * row_h + 20
    width = label_w + bar_max_w + 80
    bars = []
    for idx, (k, v) in enumerate(sorted(data.items(), key=lambda x: -x[1])):
        y = idx * row_h + 10
        bw = int((v / max_val) * bar_max_w)
        bars.append(
            f'<text x="0" y="{y + 16}" font-size="12" fill="#212529">{html.escape(str(k))}</text>'
            f'<rect x="{label_w}" y="{y + 3}" width="{bw}" height="18" rx="3" fill="{color}" />'
            f'<text x="{label_w + bw + 8}" y="{y + 16}" font-size="12" fill="#495057">{v}</text>'
        )
    return (
        f'<svg width="100%" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(bars)
        + "</svg>"
    )


def render_kv_table(data: Dict[str, Any]) -> str:
    if not data:
        return "<p><em>None</em></p>"
    rows = "".join(
        f"<tr><td><code>{html.escape(str(k))}</code></td><td>{html.escape(str(v))}</td></tr>"
        for k, v in data.items()
    )
    return f"<table><thead><tr><th>Key</th><th>Count</th></tr></thead><tbody>{rows}</tbody></table>"


def generate_report(cfg: Dict[str, Any], base_dir: Path = ML_TRAINING_ROOT) -> Path:
    reports_dir = resolve_path(cfg["dataset"]["reports_dir"], base_dir)
    stats_path = reports_dir / "dataset_statistics.json"
    if stats_path.is_file():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
    else:
        stats = compute_statistics(cfg, base_dir)

    warnings_html = "".join(
        f"<li>{html.escape(w)}</li>"
        for w in (stats.get("class_imbalance_warnings", []) + stats.get("data_leakage_warnings", []))
    ) or "<li>None</li>"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AquaSentinel Dataset Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #212529; background: #f8f9fa; }}
  h1, h2 {{ color: #0a3622; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin-bottom: 1.5rem; }}
  .card {{ background: #fff; border: 1px solid #dee2e6; border-radius: 8px; padding: 1rem; }}
  .metric {{ font-size: 1.6rem; font-weight: 700; color: #0d6efd; }}
  .label {{ font-size: 0.85rem; color: #6c757d; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; }}
  th, td {{ border: 1px solid #dee2e6; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ background: #e9ecef; }}
</style>
</head>
<body>
<h1>AquaSentinel ML Dataset Report</h1>
<div class="grid">
  <div class="card"><div class="metric">{stats['total_raw_images']}</div><div class="label">Total Raw Images</div></div>
  <div class="card"><div class="metric">{stats['verified_images_count']}</div><div class="label">Verified</div></div>
  <div class="card"><div class="metric">{stats['unverified_images_count']}</div><div class="label">Unverified</div></div>
  <div class="card"><div class="metric">{stats['rejected_images_count']}</div><div class="label">Rejected</div></div>
  <div class="card"><div class="metric">{stats['exact_duplicates_count']} / {stats['near_duplicates_count']}</div><div class="label">Exact / Near Duplicates</div></div>
  <div class="card"><div class="metric">{stats['missing_annotations_count']}</div><div class="label">Missing Annotations</div></div>
</div>

<div class="card" style="margin-bottom:1.5rem;">
  <h2>Category Distribution</h2>
  {render_bar_chart_svg("Category Distribution", stats.get("category_distribution", {}), "#0d6efd")}
</div>

<div class="grid">
  <div class="card"><h2>Split Distribution</h2>{render_kv_table(stats.get("split_distribution", {}))}</div>
  <div class="card"><h2>Quality Distribution</h2>{render_kv_table(stats.get("quality_distribution", {}))}</div>
  <div class="card"><h2>Severity Distribution</h2>{render_kv_table(stats.get("severity_distribution", {}))}</div>
  <div class="card"><h2>Resolution Distribution</h2>{render_kv_table(stats.get("resolution_distribution", {}))}</div>
</div>

<div class="card" style="margin-top:1.5rem;">
  <h2>Warnings (Class Imbalance &amp; Leakage)</h2>
  <ul>{warnings_html}</ul>
</div>
</body>
</html>
"""
    reports_dir.mkdir(parents=True, exist_ok=True)
    html_path = reports_dir / "dataset_report.html"
    json_path = reports_dir / "dataset_summary.json"
    html_path.write_text(html_doc, encoding="utf-8")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"[generate_dataset_report] wrote {html_path} and {json_path}")
    return html_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate HTML and JSON dataset reports.")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate_report(cfg, ML_TRAINING_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
