"""Run all valid and invalid test cases in ml-training/test_cases/ against ml-service."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    tc_dir = root / "test_cases"
    out = root / "reports" / "test_cases_report.md"

    lines = [
        "# AquaSentinel Test Cases Execution Report",
        "",
        "| Group | File | Status | Problem Type | Confidence | Quality |",
        "| :--- | :--- | :--- | :--- | ---: | :--- |",
    ]

    valid_files = sorted((tc_dir / "valid").glob("*"))
    valid_ok = 0
    for p in valid_files:
        raw = subprocess.check_output(["curl.exe", "-s", "-F", f"file=@{p}", "http://localhost:8000/analyze"])
        res = json.loads(raw.decode("utf-8"))
        if res.get("status") == "DETECTED":
            valid_ok += 1
        lines.append(
            f"| VALID | {p.name} | {res.get('status')} | {res.get('problemType')} | "
            f"{res.get('confidence')} | {res.get('qualityStatus')} |"
        )

    invalid_files = sorted((tc_dir / "invalid").glob("*"))
    invalid_ok = 0
    for p in invalid_files:
        raw = subprocess.check_output(["curl.exe", "-s", "-F", f"file=@{p}", "http://localhost:8000/analyze"])
        res = json.loads(raw.decode("utf-8"))
        if res.get("status") in {"NO_WATER_PROBLEM", "UNRELATED", "IMAGE_QUALITY_ISSUE", "UNCERTAIN"}:
            invalid_ok += 1
        lines.append(
            f"| INVALID | {p.name} | {res.get('status')} | {res.get('problemType')} | "
            f"{res.get('confidence')} | {res.get('qualityStatus')} |"
        )

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Valid detected: {valid_ok}/{len(valid_files)}, Invalid rejected/flagged: {invalid_ok}/{len(invalid_files)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
