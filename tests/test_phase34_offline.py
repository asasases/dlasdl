"""Offline unit tests for 1-search Phase 3 & 4 architecture."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.glm_client import VisualClues, extract_json_payload, load_env_file
from src.image_fetcher import BingImageResult, parse_bing_image_items, validate_and_normalize_image
from src.pipeline import FastPathClassifier, OpenWorldClassifier


def _make_pattern_image(path: Path, kind: str) -> Path:
    img = Image.new("RGB", (224, 224), color=(245, 245, 245))
    draw = ImageDraw.Draw(img)
    if kind == "target_grid":
        for x in range(20, 200, 30):
            draw.rectangle([x, 40, x + 15, 180], fill=(20, 60, 180))
        draw.ellipse([70, 70, 154, 154], outline=(220, 40, 40), width=6)
    elif kind == "distractor":
        draw.polygon([(112, 20), (20, 200), (204, 200)], fill=(30, 160, 50))
    else:
        for y in range(10, 210, 24):
            draw.line([(10, y), (214, y)], fill=(10, 10, 10), width=4)
    img.save(path, format="JPEG", quality=92)
    return path


class _MockGLM1Search:
    def __init__(self) -> None:
        self.clue_calls = 0
        self.synth_calls = 0
        self.last_top_matches: List[Dict[str, Any]] = []

    def extract_visual_clues(self, image_path: Path) -> VisualClues:
        self.clue_calls += 1
        return VisualClues(
            visual_desc="蓝红几何网格纹样测试物体",
            ocr_text="TEST-OBJ-02",
            search_query="TEST-OBJ-02 geometric grid",
            fallback_category="几何测试器件",
        )

    def synthesize_name_from_titles(
        self, clues: VisualClues, top_matches: List[Dict[str, Any]]
    ) -> Dict[str, str]:
        self.synth_calls += 1
        self.last_top_matches = top_matches
        return {
            "name_zh": "蓝红网格目标",
            "name_en": "blue red grid unit",
            "brief_reason": f"Top title matched: {top_matches[0]['title']}",
        }


class _MockSingleBingFetcher:
    def __init__(self, items: List[BingImageResult]) -> None:
        self.items = items
        self.search_calls = 0

    def search_with_titles(self, query: str, max_results: int = 10) -> List[BingImageResult]:
        self.search_calls += 1
        return self.items[:max_results]


class TestPhase3And4Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_fast = FastPathClassifier(PROJECT_ROOT / "config.yaml")

    def test_extract_json_payload_variants(self) -> None:
        raw = '{"a": 1, "b": "hello"}'
        self.assertEqual(extract_json_payload(raw)["a"], 1)

        fenced = "分析如下：\n```json\n{\"name_zh\": \"宇树 Go2\"}\n```\n完成。"
        self.assertEqual(extract_json_payload(fenced)["name_zh"], "宇树 Go2")

        noisy = "前缀说明 {\"visual_desc\": \"包含{花括号}的字符串\", \"ocr_text\": \"GO2\"} 尾注"
        parsed = extract_json_payload(noisy)
        self.assertEqual(parsed["ocr_text"], "GO2")

    def test_load_env_file(self) -> None:
        key_name = "UNITTEST_DUMMY_CLIP_KEY"
        os.environ.pop(key_name, None)
        with tempfile.TemporaryDirectory() as tmpdir:
            env_path = Path(tmpdir) / ".env"
            env_path.write_text(f'# comment\n{key_name}="secret_value_123"\n', encoding="utf-8")
            load_env_file(env_path)
            self.assertEqual(os.environ.get(key_name), "secret_value_123")
        os.environ.pop(key_name, None)

    def test_parse_bing_image_items_and_image_filter(self) -> None:
        html_sample = (
            '<a class="iusc" m="{&quot;turl&quot;:&quot;https://tse1.mm.bing.net/th?id=1&quot;,'
            '&quot;murl&quot;:&quot;https://example.com/a.jpg&quot;,'
            '&quot;purl&quot;:&quot;https://example.com/page1&quot;,'
            '&quot;t&quot;:&quot;\ue000Unitree\ue001 Go2 四足机器狗&quot;}"></a>'
            "<a class='iusc' m='{\"turl\":\"https://tse2.mm.bing.net/th?id=2\",\"murl\":\"https://example.com/b.png\",\"desc\":\"Fallback desc\"}'></a>"
        )
        items = parse_bing_image_items(html_sample)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["title"], "Unitree Go2 四足机器狗")
        self.assertEqual(items[0]["purl"], "https://example.com/page1")
        self.assertEqual(items[1]["title"], "Fallback desc")

        with tempfile.TemporaryDirectory() as tmpdir:
            p = _make_pattern_image(Path(tmpdir) / "ok.jpg", "target_grid")
            self.assertIsNotNone(validate_and_normalize_image(p.read_bytes()))

        tiny = Image.new("RGB", (32, 32), color=(100, 120, 140))
        buf = io.BytesIO()
        tiny.save(buf, format="JPEG")
        self.assertIsNone(validate_and_normalize_image(buf.getvalue()))

        banner = Image.new("RGB", (400, 40), color=(10, 20, 30))
        buf = io.BytesIO()
        banner.save(buf, format="JPEG")
        self.assertIsNone(validate_and_normalize_image(buf.getvalue()))

        solid = Image.new("RGB", (128, 128), color=(128, 128, 128))
        buf = io.BytesIO()
        solid.save(buf, format="JPEG")
        self.assertIsNone(validate_and_normalize_image(buf.getvalue()))

    def test_batch_encode_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            p1 = _make_pattern_image(tmp / "p1.jpg", "target_grid")
            p2 = _make_pattern_image(tmp / "p2.jpg", "distractor")
            feats = self.shared_fast.engine.encode_images([p1, p2], batch_size=2)
            self.assertEqual(feats.shape, (2, 512))
            self.assertEqual(feats.dtype, np.float32)
            np.testing.assert_allclose(np.linalg.norm(feats, axis=-1), np.ones(2), atol=1e-4)

            empty = self.shared_fast.engine.encode_images([])
            self.assertEqual(empty.shape, (0, 512))

    def test_single_search_pipeline_rerank_memory_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            target_img = _make_pattern_image(tmp / "query.jpg", "target_grid")
            ref_distractor = _make_pattern_image(tmp / "ref_dist.jpg", "distractor")
            ref_lines = _make_pattern_image(tmp / "ref_lines.jpg", "lines")
            ref_match = _make_pattern_image(tmp / "ref_match.jpg", "target_grid")
            mem_path = tmp / "visual_memory.npz"

            self.shared_fast.engine.visual_memory_path = mem_path
            self.shared_fast.engine.memory_embeddings = self.shared_fast.engine.memory_embeddings[:0]
            self.shared_fast.engine.memory_metadata = []

            mock_glm = _MockGLM1Search()
            # Intentionally place the true match at index 2 (3rd in Bing order) to test CLIP reranking
            mock_fetcher = _MockSingleBingFetcher(
                [
                    BingImageResult(title="干扰绿色三角", image_path=ref_distractor, source_url="https://x/1"),
                    BingImageResult(title="干扰横线图案", image_path=ref_lines, source_url="https://x/2"),
                    BingImageResult(title="官方蓝红网格目标标准图", image_path=ref_match, source_url="https://x/3"),
                ]
            )
            clf = OpenWorldClassifier(
                config_path=PROJECT_ROOT / "config.yaml",
                glm_client=mock_glm,
                image_fetcher=mock_fetcher,
                fast_classifier=self.shared_fast,
            )
            clf.tau_vis = 0.60

            # Run 1: strictly 1 Bing search -> CLIP puts ref_match #1 -> GLM synthesizes name -> saves memory
            res1 = clf.classify(target_img, enable_slow_path=True, update_memory=True)
            self.assertEqual(res1["route"], "SLOW_PATH_VERIFIED")
            self.assertEqual(res1["label_zh"], "蓝红网格目标")
            self.assertFalse(res1["fallback_used"])
            self.assertEqual(mock_fetcher.search_calls, 1)
            self.assertEqual(mock_glm.clue_calls, 1)
            self.assertEqual(mock_glm.synth_calls, 1)
            self.assertEqual(res1["ranked_refs"][0]["title"], "官方蓝红网格目标标准图")
            self.assertGreaterEqual(res1["best_vis_sim"], 0.95)
            self.assertTrue(mem_path.is_file())

            # Run 2: hits visual memory with 0 new GLM or Bing calls
            res2 = clf.classify(target_img, enable_slow_path=True, update_memory=True)
            self.assertEqual(res2["route"], "MEMORY_HIT")
            self.assertEqual(res2["label_zh"], "蓝红网格目标")
            self.assertEqual(mock_fetcher.search_calls, 1)
            self.assertEqual(mock_glm.clue_calls, 1)
            self.assertEqual(mock_glm.synth_calls, 1)

            # Fallback case: top_vis_sim < tau_vis skips synthesize_name_from_titles & does not save memory
            self.shared_fast.engine.memory_embeddings = self.shared_fast.engine.memory_embeddings[:0]
            self.shared_fast.engine.memory_metadata = []
            mock_glm_fb = _MockGLM1Search()
            mock_fetcher_fb = _MockSingleBingFetcher(
                [BingImageResult(title="不相关图", image_path=ref_distractor, source_url="https://x/1")]
            )
            clf_fb = OpenWorldClassifier(
                config_path=PROJECT_ROOT / "config.yaml",
                glm_client=mock_glm_fb,
                image_fetcher=mock_fetcher_fb,
                fast_classifier=self.shared_fast,
            )
            clf_fb.tau_vis = 0.99
            res_fb = clf_fb.classify(target_img, enable_slow_path=True, update_memory=True)
            self.assertEqual(res_fb["route"], "SLOW_PATH_FALLBACK")
            self.assertEqual(res_fb["label_zh"], "几何测试器件")
            self.assertTrue(res_fb["fallback_used"])
            self.assertEqual(mock_fetcher_fb.search_calls, 1)
            self.assertEqual(mock_glm_fb.clue_calls, 1)
            self.assertEqual(mock_glm_fb.synth_calls, 0)
            self.assertEqual(len(self.shared_fast.engine.memory_metadata), 0)


if __name__ == "__main__":
    unittest.main()
