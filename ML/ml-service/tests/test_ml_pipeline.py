"""Automated tests for AquaSentinel ML 2.0 preprocessing, quality gate, and FastAPI endpoints."""

from __future__ import annotations

import importlib.util
import io
import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "ml-service"))

import app as ml_app  # noqa: E402
from preprocessing import (  # noqa: E402
    prepare_classifier_tensor,
    prepare_embedding_tensor,
    validate_and_decode,
)

_trn_spec = importlib.util.spec_from_file_location(
    "trn_preprocessing", REPO_ROOT / "ml-training" / "scripts" / "preprocessing.py"
)
_trn_mod = importlib.util.module_from_spec(_trn_spec)
sys.modules["trn_preprocessing"] = _trn_mod
_trn_spec.loader.exec_module(_trn_mod)
decode_image_with_exif = _trn_mod.decode_image_with_exif
image_to_tensor = _trn_mod.image_to_tensor
PreprocessSpec = _trn_mod.PreprocessSpec


def make_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestMlPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ml_app.registry.load()
        cls.client = TestClient(ml_app.app)

    def test_health_and_version_endpoints(self) -> None:
        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")
        self.assertTrue(r_health.json()["embeddingModelLoaded"])

        r_ver = self.client.get("/version")
        self.assertEqual(r_ver.status_code, 200)
        self.assertIn("PIPELINE_LEAKAGE", r_ver.json()["taxonomy"])
        self.assertIn("NO_WATER_PROBLEM", r_ver.json()["taxonomy"])
        self.assertIn("UNRELATED", r_ver.json()["taxonomy"])
        self.assertIn("UNCERTAIN", r_ver.json()["taxonomy"])

    def test_preprocessing_equivalence_training_vs_inference(self) -> None:
        img = Image.new("RGB", (320, 180), color=(40, 120, 200))
        raw = make_png_bytes(img)
        inf_img = validate_and_decode(raw)
        trn_img = decode_image_with_exif(raw)

        t_inf = prepare_classifier_tensor(inf_img, resize_method="letterbox_pad")
        t_trn = image_to_tensor(trn_img, PreprocessSpec(resize_strategy="letterbox_pad"))
        self.assertEqual(t_inf.shape, (1, 3, 224, 224))
        self.assertTrue(np.allclose(t_inf, t_trn, atol=1e-6))

        emb_tensor = prepare_embedding_tensor(inf_img)
        self.assertEqual(emb_tensor.shape, (1, 224, 224, 3))

    def test_quality_gate_blurry_dark_blank_corrupted_unsupported_oversized(self) -> None:
        # Very dark image
        dark = Image.new("RGB", (224, 224), color=(5, 5, 5))
        r_dark = self.client.post("/analyze", files={"file": ("dark.png", make_png_bytes(dark), "image/png")})
        self.assertEqual(r_dark.status_code, 200)
        self.assertEqual(r_dark.json()["status"], "IMAGE_QUALITY_ISSUE")

        # Blurry image (low-frequency smooth gradient + heavy GaussianBlur)
        x = np.linspace(40, 180, 224, dtype=np.uint8)
        grad = np.tile(x, (224, 1))
        blurry_img = Image.fromarray(np.stack([grad, grad, grad], axis=-1)).filter(ImageFilter.GaussianBlur(radius=12))
        r_blur = self.client.post("/analyze", files={"file": ("blur.png", make_png_bytes(blurry_img), "image/png")})
        self.assertEqual(r_blur.status_code, 200)
        self.assertEqual(r_blur.json()["status"], "IMAGE_QUALITY_ISSUE")
        self.assertEqual(r_blur.json()["qualityStatus"], "BLURRY")

        # Corrupted bytes
        r_bad = self.client.post("/analyze", files={"file": ("bad.jpg", b"\x00\x01\x02", "image/jpeg")})
        self.assertEqual(r_bad.status_code, 400)
        self.assertEqual(r_bad.json()["qualityStatus"], "CORRUPTED")

        # Unsupported image format (GIF)
        gif_buf = io.BytesIO()
        Image.new("RGB", (100, 100), color=(50, 100, 150)).save(gif_buf, format="GIF")
        r_gif = self.client.post("/analyze", files={"file": ("anim.gif", gif_buf.getvalue(), "image/gif")})
        self.assertEqual(r_gif.status_code, 400)
        self.assertEqual(r_gif.json()["qualityStatus"], "UNSUPPORTED_FORMAT")

        # Oversized (> 5 MB)
        oversized = b"\xff\xd8\xff" + b"0" * (5 * 1024 * 1024 + 10)
        r_big = self.client.post("/analyze", files={"file": ("big.jpg", oversized, "image/jpeg")})
        self.assertEqual(r_big.status_code, 413)
        self.assertEqual(r_big.json()["qualityStatus"], "OVERSIZED")

    def test_unrelated_and_embed_endpoints_on_repo_assets(self) -> None:
        team_path = next((REPO_ROOT / "ml-training" / "dataset" / "raw" / "unrelated").glob("unrelated_picsum_*.jpg"))
        with open(team_path, "rb") as f:
            r_team = self.client.post("/analyze", files={"file": (team_path.name, f.read(), "image/jpeg")})
        self.assertEqual(r_team.status_code, 200)
        self.assertIn(r_team.json()["status"], {"UNRELATED", "UNCERTAIN"})

        with open(team_path, "rb") as f:
            r_emb = self.client.post("/embed", files={"file": (team_path.name, f.read(), "image/jpeg")})
        self.assertEqual(r_emb.status_code, 200)
        self.assertEqual(r_emb.json()["dimension"], 576)


if __name__ == "__main__":
    unittest.main(verbosity=2)
