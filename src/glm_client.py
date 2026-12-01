"""Module 3 (Part A): GLM multimodal visual clue extraction & title-based name synthesis."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import requests
from PIL import Image


def load_env_file(env_path: Union[str, Path]) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    path = Path(env_path)
    if not path.is_file():
        return

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


def _find_balanced_json(text: str) -> Optional[str]:
    """Extract the first balanced {...} or [...] JSON substring, respecting quoted strings."""
    start_idx = -1
    open_ch = ""
    close_ch = ""
    for i, ch in enumerate(text):
        if ch == "{":
            start_idx, open_ch, close_ch = i, "{", "}"
            break
        if ch == "[":
            start_idx, open_ch, close_ch = i, "[", "]"
            break
    if start_idx == -1:
        return None

    depth = 0
    in_string = False
    escape = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return None


def extract_json_payload(text: str) -> Any:
    """Parse JSON from raw text, markdown code fences, or mixed prose."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty response text cannot be parsed as JSON.")

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    for block in fence_matches:
        block_str = block.strip()
        try:
            return json.loads(block_str)
        except json.JSONDecodeError:
            balanced = _find_balanced_json(block_str)
            if balanced:
                try:
                    return json.loads(balanced)
                except json.JSONDecodeError:
                    continue

    balanced = _find_balanced_json(cleaned)
    if balanced:
        return json.loads(balanced)

    raise ValueError(f"Could not extract valid JSON from model response: {cleaned[:200]}")


def encode_image_to_data_url(image_path: Union[str, Path], max_side: int = 1024) -> str:
    """Read an image, resize if oversized, and encode as JPEG base64 data URL."""
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@dataclass
class VisualClues:
    """Unbiased structured visual clues extracted from an unknown image."""

    visual_desc: str
    ocr_text: str
    search_query: str
    fallback_category: str
    raw_response: str = ""


@dataclass
class CandidateClass:
    """Candidate unseen category recalled via search."""

    name_zh: str
    name_en: str
    image_query: str
    brief_reason: str = ""


CLUE_EXTRACTION_PROMPT = """你是一个严谨的视觉线索提取专家。当前图片未能被已知常规词表准确识别，请不要直接猜测它的具体品牌、具体型号或具体地名。
请严格仅根据图中肉眼可见的客观视觉事实，输出一个标准 JSON 对象（不要包含其他多余解释文字），必须包含以下 4 个字段：
1. "visual_desc": 客观描述主体的外观形态、颜色、材质、关键结构部件及所处场景（禁止猜测具体品牌/型号/地名）。
2. "ocr_text": 逐字抄录图中清晰可见的英文、数字、汉字、Logo 或铭牌文字（没有清晰文字则填 ""）。
3. "search_query": 构造 1 条适合必应图片搜索的精简关键词（3~8 个核心词，空格分隔，禁止长句和废话；优先保留关键 OCR 文字，若无 OCR 则用核心颜色+结构部件+上位类别词，如 "yellow skid steer loader" 或 "UNITREE GO2 quadruped robot"）。
4. "fallback_category": 给出保守、稳妥的上位大类或功能类别名称（例如“四足机器狗”、“工程装载机”、“智能手机”、“便携检测仪器”、“传统古镇街道”），严禁编造具体型号。

输出格式示例：
{"visual_desc": "...", "ocr_text": "...", "search_query": "...", "fallback_category": "..."}"""


TITLE_SYNTHESIS_PROMPT = """你是一个开放世界图像定名专家。系统已经通过视觉检索从互联网图片库中找到了与待测图片最相似的参考图及其网页标题（已按 CLIP 图像-图像余弦相似度从高到低排序）。
请结合待测图片的客观线索与这些高相似参考图的网页标题，提炼出一个干净、准确、标准化的具体类别/产品型号/物种/地点名称。

【待测图片客观线索】
- OCR 文字：{ocr_text}
- 外观描述：{visual_desc}
- 保守兜底大类：{fallback_category}

【CLIP 图-图相似度 Top 参考图网页标题】
{top_titles_block}

要求：
1. 重点参考 CLIP 相似度最高的前几条标题与 OCR 文字，过滤掉“图片、报价、多少钱、高清壁纸、电商促销词”等网页噪音；
2. 若多个标题指向同一具体产品型号或类别，提炼出最标准的中文名与英文名；
3. 严格输出标准 JSON 对象（不要包含其他多余文字）：
{{"name_zh": "标准化中文名称", "name_en": "Standard English Name", "brief_reason": "一句话说明命名依据"}}"""


CANDIDATE_SEARCH_PROMPT = """你是一个开放世界图像识别检索助手。请利用联网搜索工具，根据以下从未知图片中提取的客观线索，查找最可能对应的具体物体名称、产品型号、生物物种或地点名称。

【客观视觉线索】
- 外观描述：{visual_desc}
- 图中文字(OCR)：{ocr_text}
- 建议检索词：{search_query}
- 保守上位类别：{fallback_category}

请检索后给出最多 {max_candidates} 个最有可能的具体候选类别（按可能性从高到低排序，并去重）。
严格输出标准 JSON 对象（不要输出多余解释）：
{{
  "candidates": [
    {{
      "name_zh": "中文具体名称或型号",
      "name_en": "English specific name or model",
      "image_query": "最适合在必应图片搜索到该物体标准正面/外观参考图的关键词（优先英文或中英型号）",
      "brief_reason": "一句话说明与视觉线索的匹配依据"
    }}
  ]
}}"""


class GLMClient:
    """REST client for Zhipu BigModel (glm-5.3-flash) vision clues & title synthesis."""

    def __init__(
        self,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4/chat/completions",
        model: str = "glm-5.3-flash",
        api_key: Optional[str] = None,
        api_key_env: str = "ZHIPU_API_KEY",
        timeout_sec: int = 60,
        enable_web_search: bool = False,
        env_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if env_path is not None:
            load_env_file(env_path)

        self.base_url = base_url
        self.model = model
        self.api_key_env = api_key_env
        self._explicit_api_key = api_key
        self.timeout_sec = int(timeout_sec)
        self.enable_web_search = bool(enable_web_search)

    def _resolve_api_key(self) -> str:
        key = self._explicit_api_key or os.environ.get(self.api_key_env, "")
        if not key:
            raise ValueError(
                f"Missing GLM API key. Set {self.api_key_env} in .env or environment."
            )
        return key

    def _post_chat(self, payload: Dict[str, Any]) -> str:
        api_key = self._resolve_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        resp = requests.post(
            self.base_url,
            headers=headers,
            json=payload,
            timeout=self.timeout_sec,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"GLM API error HTTP {resp.status_code}: {resp.text[:500]}"
            )

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"GLM API returned no choices: {str(data)[:400]}")

        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            parts = [
                str(block.get("text", ""))
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            ]
            return "\n".join(parts).strip()
        return str(content).strip()

    def extract_visual_clues(self, image_path: Union[str, Path]) -> VisualClues:
        """Call GLM multimodal once (without web_search) to extract unbiased clues."""
        data_url = encode_image_to_data_url(image_path)
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": CLUE_EXTRACTION_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "temperature": 0.2,
        }
        raw = self._post_chat(payload)
        parsed = extract_json_payload(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for visual clues, got {type(parsed).__name__}")

        visual_desc = str(parsed.get("visual_desc", "")).strip()
        ocr_text = str(parsed.get("ocr_text", "")).strip()
        search_query = str(parsed.get("search_query", "")).strip()
        fallback_category = str(parsed.get("fallback_category", "")).strip()

        if not search_query:
            search_query = f"{ocr_text} {fallback_category}".strip() or visual_desc[:80]
        if not fallback_category:
            fallback_category = "未知物体"

        return VisualClues(
            visual_desc=visual_desc,
            ocr_text=ocr_text,
            search_query=search_query,
            fallback_category=fallback_category,
            raw_response=raw,
        )

    def synthesize_name_from_titles(
        self, clues: VisualClues, top_matches: List[Dict[str, Any]]
    ) -> Dict[str, str]:
        """Distill a standardized name from Top-K CLIP-reranked Bing webpage titles (no web_search)."""
        lines = []
        for idx, item in enumerate(top_matches, start=1):
            sim = item.get("vis_sim", 0.0)
            title = str(item.get("title", "")).strip() or "(无标题)"
            lines.append(f"{idx}. [CLIP图-图相似度={sim:.4f}] {title}")
        top_titles_block = "\n".join(lines) if lines else "(无可用标题)"

        prompt = TITLE_SYNTHESIS_PROMPT.format(
            ocr_text=clues.ocr_text or "无",
            visual_desc=clues.visual_desc or "无",
            fallback_category=clues.fallback_category or "未知物体",
            top_titles_block=top_titles_block,
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        raw = self._post_chat(payload)
        parsed = extract_json_payload(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for title synthesis, got {type(parsed).__name__}")

        name_zh = str(parsed.get("name_zh", "")).strip() or clues.fallback_category
        name_en = str(parsed.get("name_en", "")).strip() or name_zh
        brief_reason = str(parsed.get("brief_reason", "")).strip()
        return {
            "name_zh": name_zh,
            "name_en": name_en,
            "brief_reason": brief_reason,
        }

    def search_candidates(
        self, clues: VisualClues, max_candidates: int = 4
    ) -> List[CandidateClass]:
        """Optional legacy helper: recall candidates via GLM + web_search."""
        prompt = CANDIDATE_SEARCH_PROMPT.format(
            visual_desc=clues.visual_desc or "无",
            ocr_text=clues.ocr_text or "无",
            search_query=clues.search_query or clues.fallback_category,
            fallback_category=clues.fallback_category or "未知物体",
            max_candidates=max_candidates,
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
        }
        if self.enable_web_search:
            payload["tools"] = [{"type": "web_search", "web_search": {"enable": True}}]

        raw = self._post_chat(payload)
        parsed = extract_json_payload(raw)

        if isinstance(parsed, dict):
            items = parsed.get("candidates", [])
        elif isinstance(parsed, list):
            items = parsed
        else:
            items = []

        results: List[CandidateClass] = []
        seen = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            name_zh = str(item.get("name_zh", "")).strip()
            name_en = str(item.get("name_en", "")).strip()
            image_query = str(item.get("image_query", "")).strip() or name_en or name_zh
            brief_reason = str(item.get("brief_reason", "")).strip()
            if not name_zh and not name_en:
                continue
            dedup_key = (name_zh.lower(), name_en.lower())
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            results.append(
                CandidateClass(
                    name_zh=name_zh or name_en,
                    name_en=name_en or name_zh,
                    image_query=image_query,
                    brief_reason=brief_reason,
                )
            )
            if len(results) >= max_candidates:
                break

        return results
