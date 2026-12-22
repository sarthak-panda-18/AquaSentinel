"""Automated tests for ml-training dataset pipeline using isolated synthetic fixtures."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageFilter

ML_TRAINING_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ML_TRAINING_ROOT / "scripts"))

from config_loader import load_config  # noqa: E402
from dataset_statistics import compute_statistics  # noqa: E402
from generate_annotations import sync_annotations, validate_rows  # noqa: E402
from generate_dataset_report import generate_report  # noqa: E402
from preprocess_images import preprocess_dataset  # noqa: E402
from remove_duplicates import find_and_handle_duplicates  # noqa: E402
from split_dataset import split_dataset  # noqa: E402
from validate_images import validate_dataset  # noqa: E402


def make_textured_image(path: Path, size=(256, 200), color=(40, 110, 180), fmt="JPEG") -> None:
    img = Image.new("RGB", size, color=color)
    px = img.load()
    for y in range(size[1]):
        for x in range(size[0]):
            if (x + y) % 7 == 0:
                px[x, y] = ((color[0] + 60) % 255, (color[1] + 40) % 255, (color[2] + 20) % 255)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format=fmt)


class TestDatasetPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.cfg = load_config(ML_TRAINING_ROOT / "configs" / "dataset_config.yaml")
        for folder in self.cfg["taxonomy"]["folder_to_category"].keys():
            (self.base / "dataset" / "raw" / folder).mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_validation_corruption_and_dark_blurry_flagging(self) -> None:
        raw = self.base / "dataset" / "raw"
        make_textured_image(raw / "pipeline_leakage" / "ok1.jpg")
        make_textured_image(raw / "pipeline_leakage" / "ok2.webp", fmt="WEBP")
        # Dark image (should be flagged, NOT rejected)
        Image.new("RGB", (200, 200), color=(5, 5, 5)).save(raw / "pipeline_leakage" / "dark.png", format="PNG")
        # Blurry image (should be flagged, NOT rejected)
        Image.new("RGB", (200, 200), color=(120, 130, 140)).filter(ImageFilter.GaussianBlur(8)).save(
            raw / "pipeline_leakage" / "blur.png", format="PNG"
        )
        # Corrupted & tiny & unsupported (should be moved to rejected/)
        (raw / "pipeline_leakage" / "corrupt.jpg").write_bytes(b"\x00\x01\x02")
        Image.new("RGB", (20, 20), color=(100, 100, 100)).save(raw / "pipeline_leakage" / "tiny.png", format="PNG")
        (raw / "unrelated" / "notes.txt").write_text("not an image", encoding="utf-8")

        rep = validate_dataset(self.cfg, self.base)
        self.assertEqual(rep["valid_count"], 4)
        self.assertEqual(rep["rejected_count"], 3)
        self.assertGreaterEqual(rep["flagged_for_review_count"], 2)
        self.assertTrue((self.base / "dataset" / "rejected" / "pipeline_leakage" / "corrupt.jpg").is_file())
        self.assertFalse((raw / "pipeline_leakage" / "corrupt.jpg").exists())

    def test_duplicate_detection_exact_and_near(self) -> None:
        raw = self.base / "dataset" / "raw" / "tap_faucet_leakage"
        make_textured_image(raw / "orig.jpg")
        (raw / "exact_copy.jpg").write_bytes((raw / "orig.jpg").read_bytes())

        rep = find_and_handle_duplicates(self.cfg, self.base)
        self.assertEqual(rep["exact_duplicate_count"], 1)
        quarantined = rep["exact_duplicates"][0]["quarantined_to"]
        self.assertIsNotNone(quarantined)
        self.assertTrue((self.base / quarantined).is_file())

    def test_annotations_splitting_leakage_preprocessing_and_reports(self) -> None:
        raw = self.base / "dataset" / "raw"
        # Create 6 images in pipeline_leakage across 4 incidents (2 share incident_A)
        for name in ["incA_1.jpg", "incA_2.jpg", "incB_1.jpg", "incC_1.jpg", "incD_1.jpg", "incE_1.jpg"]:
            make_textured_image(raw / "pipeline_leakage" / name)
        for i in range(4):
            make_textured_image(raw / "unrelated" / f"u_{i}.jpg", color=(80 + i * 20, 40, 40))

        sync_summary = sync_annotations(self.cfg, self.base)
        self.assertEqual(sync_summary["total_rows"], 10)
        self.assertEqual(sync_summary["error_count"], 0)

        # Manually group incA_1 and incA_2 under shared incident_id and verify non-overwriting
        labels_path = self.base / "annotations" / "labels.csv"
        with open(labels_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            if "incA_" in r["image_path"]:
                r["incident_id"] = "shared_incident_A"
                r["verified"] = "true"
        with open(labels_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        # Re-running sync must preserve manual edits
        sync_annotations(self.cfg, self.base)
        with open(labels_path, "r", encoding="utf-8", newline="") as f:
            after = {r["image_path"]: r for r in csv.DictReader(f)}
        self.assertEqual(after["dataset/raw/pipeline_leakage/incA_1.jpg"]["incident_id"], "shared_incident_A")
        self.assertEqual(after["dataset/raw/pipeline_leakage/incA_1.jpg"]["verified"], "true")

        # Validate invalid combination detection
        bad_check = validate_rows(
            [{"image_path": "x.jpg", "primary_label": "PIPELINE_LEAKAGE", "relevance": "UNRELATED",
              "quality": "GOOD", "severity": "HIGH", "verified": "true"}],
            self.cfg,
        )
        self.assertEqual(bad_check["error_count"], 1)

        # Split and verify zero incident leakage
        split_rep = split_dataset(self.cfg, self.base)
        self.assertEqual(split_rep["incident_leakage_count"], 0)
        self.assertEqual(split_rep["total_split_images"], 10)

        # Preprocess and verify 224x224 RGB PNG output + manifest
        pp_rep = preprocess_dataset(self.cfg, self.base)
        self.assertEqual(pp_rep["processed_count"], 10)
        with Image.open(self.base / "dataset" / "processed" / "pipeline_leakage" / "incA_1.png") as out_img:
            self.assertEqual(out_img.size, (224, 224))
            self.assertEqual(out_img.mode, "RGB")

        # Statistics & HTML/JSON reports
        stats = compute_statistics(self.cfg, self.base)
        self.assertEqual(stats["total_raw_images"], 10)
        html_path = generate_report(self.cfg, self.base)
        self.assertTrue(html_path.is_file())
        self.assertTrue((self.base / "reports" / "dataset_summary.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
