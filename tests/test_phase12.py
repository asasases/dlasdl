"""Offline unit tests for Phase 1 & 2 (no API key or internet required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.clip_engine import CLIPEngine
from src.ood_gate import OODGate


class TestPhase1And2Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CLIPEngine(
            model_name="ViT-B/16",
            device="auto",
            cache_dir="C:/Users/Lenovo/.cache/clip",
        )

    def test_vocabularies_disjoint_and_sized(self) -> None:
        with open(PROJECT_ROOT / "data" / "known_classes.json", "r", encoding="utf-8") as f:
            known = json.load(f)
        with open(PROJECT_ROOT / "data" / "neg_labels.json", "r", encoding="utf-8") as f:
            neg = json.load(f)

        self.assertGreaterEqual(len(known), 50)
        self.assertGreaterEqual(len(neg), 200)

        known_en = {item["en"].strip().lower() for item in known}
        neg_set = {item.strip().lower() for item in neg}
        self.assertEqual(len(known_en), len(known), "Duplicate known_classes entries")
        self.assertEqual(len(neg_set), len(neg), "Duplicate neg_labels entries")
        self.assertEqual(known_en & neg_set, set(), "Overlap found between known and neg labels")

    def test_clip_engine_real_load_and_encode(self) -> None:
        img = Image.new("RGB", (224, 224), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 60, 180, 160], fill=(30, 80, 160))

        img_feat = self.engine.encode_image(img)
        self.assertEqual(img_feat.shape, (512,))
        self.assertEqual(img_feat.dtype, np.float32)
        self.assertTrue(np.isfinite(img_feat).all())
        self.assertAlmostEqual(float(np.linalg.norm(img_feat)), 1.0, places=4)

        text_feats = self.engine.encode_texts(["a photo of a blue box", "a photo of a cat"])
        self.assertEqual(text_feats.shape, (2, 512))
        self.assertEqual(text_feats.dtype, np.float32)
        self.assertTrue(np.isfinite(text_feats).all())
        norms = np.linalg.norm(text_feats, axis=-1)
        np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-4)

        sims = self.engine.compute_similarities(img_feat, text_feats)
        self.assertEqual(sims.shape, (2,))
        self.assertTrue(np.all((sims >= -1.01) & (sims <= 1.01)))

    def test_ood_gate_all_branches_and_stability(self) -> None:
        gate = OODGate(temperature=0.01, tau_ood=0.50, tau_sim=0.22, tau_ent=0.60, tau_margin=0.15)

        # 1. Strong ID sample -> pass fast path
        s_known_id = np.full(10, 0.15, dtype=np.float32)
        s_known_id[3] = 0.32
        s_neg_low = np.full(20, 0.16, dtype=np.float32)
        d_id = gate.evaluate(s_known_id, s_neg_low)
        self.assertFalse(d_id.is_ood)
        self.assertEqual(d_id.reasons, [])
        self.assertEqual(d_id.top1_idx, 3)
        self.assertGreater(d_id.score_id, 0.99)

        # 2. NegLabel OOD -> intercepted due to low_neglabel_score
        s_known_mid = np.full(10, 0.15, dtype=np.float32)
        s_known_mid[0] = 0.25
        s_neg_high = np.full(20, 0.15, dtype=np.float32)
        s_neg_high[5] = 0.29
        d_neg = gate.evaluate(s_known_mid, s_neg_high)
        self.assertTrue(d_neg.is_ood)
        self.assertIn("low_neglabel_score", d_neg.reasons)

        # 3. Low max similarity -> intercepted
        s_known_low = np.full(10, 0.10, dtype=np.float32)
        s_known_low[1] = 0.19
        s_neg_very_low = np.full(20, 0.05, dtype=np.float32)
        d_low = gate.evaluate(s_known_low, s_neg_very_low)
        self.assertTrue(d_low.is_ood)
        self.assertIn("low_max_similarity", d_low.reasons)

        # 4. High entropy + low margin -> intercepted
        s_known_flat = np.full(20, 0.23, dtype=np.float32)
        s_known_flat[0] = 0.235
        s_known_flat[1] = 0.234
        d_ent = gate.evaluate(s_known_flat, s_neg_very_low)
        self.assertTrue(d_ent.is_ood)
        self.assertIn("high_entropy_low_margin", d_ent.reasons)

        # 5. Numerical stability at very small temperature
        gate_sharp = OODGate(temperature=0.005)
        d_sharp = gate_sharp.evaluate(s_known_id, s_neg_low)
        self.assertTrue(np.isfinite(d_sharp.score_id))
        self.assertTrue(np.isfinite(d_sharp.h_norm))
        self.assertTrue(np.isfinite(d_sharp.margin))

    def test_visual_memory_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mem_path = Path(tmpdir) / "visual_memory.npz"
            vec = np.zeros(512, dtype=np.float32)
            vec[0] = 1.0

            self.engine.memory_embeddings = np.zeros((0, 512), dtype=np.float32)
            self.engine.memory_metadata = []
            self.engine.add_to_visual_memory(vec, label_en="test_widget", label_zh="测试装置")
            self.engine.save_visual_memory(mem_path)

            # Reset and reload from disk
            self.engine.memory_embeddings = np.zeros((0, 512), dtype=np.float32)
            self.engine.memory_metadata = []
            self.engine.load_visual_memory(mem_path)

            hit = self.engine.query_visual_memory(vec, threshold=0.80)
            self.assertIsNotNone(hit)
            self.assertEqual(hit["label_en"], "test_widget")
            self.assertGreater(hit["similarity"], 0.99)

            orth = np.zeros(512, dtype=np.float32)
            orth[1] = 1.0
            self.assertIsNone(self.engine.query_visual_memory(orth, threshold=0.80))

    def test_main_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "sample.png"
            out_json = tmp / "result.json"

            img = Image.new("RGB", (256, 256), color=(255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.ellipse([60, 60, 196, 196], fill=(200, 40, 40))
            img.save(img_path)

            cmd = [
                sys.executable,
                "-B",
                str(PROJECT_ROOT / "main.py"),
                "--image",
                str(img_path),
                "--config",
                str(PROJECT_ROOT / "config.yaml"),
                "--fast-only",
                "--save-json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
            self.assertTrue(out_json.is_file())

            with open(out_json, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(len(payload), 1)
            item = payload[0]
            self.assertIn(item["route"], {"MEMORY_HIT", "FAST_PATH_ID", "OOD_INTERCEPTED"})
            self.assertIn("s_max", item)
            self.assertIn("score_id", item)
            self.assertIn("h_norm", item)
            self.assertIn("margin", item)
            self.assertIn("topk", item)


if __name__ == "__main__":
    unittest.main()
