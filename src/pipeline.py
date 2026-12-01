"""End-to-end Open-World Image Classification pipeline (1-search CLIP rerank architecture)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import yaml

from src.clip_engine import CLIPEngine, _l2_normalize_np
from src.glm_client import GLMClient, VisualClues
from src.image_fetcher import BingImageFetcher, BingImageResult
from src.ood_gate import OODGate

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class FastPathClassifier:
    """Phase 1+2 classifier combining visual memory, CLIP known classes, and OODGate."""

    def __init__(self, config_path: Union[str, Path] = PROJECT_ROOT / "config.yaml") -> None:
        cfg_file = Path(config_path).resolve()
        self.base_dir = cfg_file.parent
        self.config = load_config(cfg_file)

        clip_cfg = self.config.get("clip", {})
        paths_cfg = self.config.get("paths", {})
        gate_cfg = self.config.get("ood_gate", {})

        self.known_path = _resolve_path(
            paths_cfg.get("known_classes", "data/known_classes.json"), self.base_dir
        )
        self.neg_path = _resolve_path(
            paths_cfg.get("neg_labels", "data/neg_labels.json"), self.base_dir
        )
        self.memory_path = _resolve_path(
            paths_cfg.get("visual_memory", "data/visual_memory.npz"), self.base_dir
        )
        self.memory_threshold = float(gate_cfg.get("memory_sim_threshold", 0.80))

        with open(self.known_path, "r", encoding="utf-8") as f:
            self.known_classes: List[Dict[str, Any]] = json.load(f)
        with open(self.neg_path, "r", encoding="utf-8") as f:
            self.neg_labels: List[str] = json.load(f)

        self.engine = CLIPEngine(
            model_name=clip_cfg.get("model_name", "ViT-B/16"),
            device=clip_cfg.get("device", "auto"),
            cache_dir=clip_cfg.get("cache_dir"),
            visual_memory_path=self.memory_path,
        )
        self.gate = OODGate(
            temperature=float(gate_cfg.get("temperature", 0.01)),
            tau_ood=float(gate_cfg.get("tau_ood", 0.50)),
            tau_sim=float(gate_cfg.get("tau_sim", 0.22)),
            tau_ent=float(gate_cfg.get("tau_ent", 0.60)),
            tau_margin=float(gate_cfg.get("tau_margin", 0.15)),
        )

        template = clip_cfg.get("prompt_template", "a photo of a {label}")
        known_prompts = [
            item.get("prompt") or template.format(label=item["en"])
            for item in self.known_classes
        ]
        neg_prompts = [template.format(label=neg) for neg in self.neg_labels]

        self.known_text_feats = self.engine.encode_texts(known_prompts)
        self.neg_text_feats = self.engine.encode_texts(neg_prompts)

    def _classify_with_feature(
        self, image_path: Union[str, Path]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        t0 = time.perf_counter()
        img_path = Path(image_path)
        img_feat = self.engine.encode_image(img_path)

        mem_hit = self.engine.query_visual_memory(img_feat, threshold=self.memory_threshold)
        s_known = self.engine.compute_similarities(img_feat, self.known_text_feats)
        s_neg = self.engine.compute_similarities(img_feat, self.neg_text_feats)
        decision = self.gate.evaluate(s_known, s_neg)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        topk = [
            {
                "en": self.known_classes[idx]["en"],
                "zh": self.known_classes[idx].get("zh", ""),
                "cos_sim": round(cos_sim, 4),
                "prob": round(prob, 4),
            }
            for idx, cos_sim, prob in decision.topk
        ]

        if mem_hit is not None:
            route = "MEMORY_HIT"
            label_en = mem_hit["label_en"]
            label_zh = mem_hit.get("label_zh", "")
            memory_sim = round(float(mem_hit["similarity"]), 4)
        elif decision.is_ood:
            route = "OOD_INTERCEPTED"
            label_en = "[待阶段3 GLM+方案B验证]"
            label_zh = "[待阶段3 GLM+方案B验证]"
            memory_sim = None
        else:
            route = "FAST_PATH_ID"
            top_item = self.known_classes[decision.top1_idx]
            label_en = top_item["en"]
            label_zh = top_item.get("zh", "")
            memory_sim = None

        result = {
            "image": str(img_path),
            "filename": img_path.name,
            "route": route,
            "label_en": label_en,
            "label_zh": label_zh,
            "is_ood": bool(decision.is_ood) if mem_hit is None else False,
            "reasons": [] if mem_hit is not None else decision.reasons,
            "s_max": round(decision.s_max, 4),
            "score_id": round(decision.score_id, 4),
            "h_norm": round(decision.h_norm, 4),
            "margin": round(decision.margin, 4),
            "top1_prob": round(decision.top1_prob, 4),
            "memory_sim": memory_sim,
            "topk": topk,
            "latency_ms": round(latency_ms, 2),
        }
        return img_feat, result

    def classify(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """Run fast-path CLIP classification and OOD interception on a single image."""
        _, result = self._classify_with_feature(image_path)
        return result


class OpenWorldClassifier:
    """1-search Open-World Classifier: Fast CLIP -> GLM clues -> 1 Bing search -> Batch CLIP rerank -> Title synthesis."""

    def __init__(
        self,
        config_path: Union[str, Path] = PROJECT_ROOT / "config.yaml",
        glm_client: Optional[GLMClient] = None,
        image_fetcher: Optional[BingImageFetcher] = None,
        fast_classifier: Optional[FastPathClassifier] = None,
    ) -> None:
        cfg_file = Path(config_path).resolve()
        self.base_dir = cfg_file.parent
        self.fast = fast_classifier or FastPathClassifier(cfg_file)
        self.config = self.fast.config

        glm_cfg = self.config.get("glm", {})
        bing_cfg = self.config.get("bing_image", {})
        ver_cfg = self.config.get("verifier", {})

        self.max_bing_results = int(bing_cfg.get("max_results", 10))
        self.tau_vis = float(ver_cfg.get("tau_vis", 0.60))
        self.top_k_titles = max(1, int(ver_cfg.get("top_k_titles", 3)))
        self.auto_update_memory = bool(ver_cfg.get("auto_update_memory", True))

        if glm_client is not None:
            self.glm = glm_client
        else:
            self.glm = GLMClient(
                base_url=glm_cfg.get(
                    "base_url", "https://open.bigmodel.cn/api/paas/v4/chat/completions"
                ),
                model=glm_cfg.get("model", "glm-5.3-flash"),
                api_key_env=glm_cfg.get("api_key_env", "ZHIPU_API_KEY"),
                timeout_sec=int(glm_cfg.get("timeout_sec", 60)),
                enable_web_search=bool(glm_cfg.get("enable_web_search", False)),
                env_path=self.base_dir / ".env",
            )

        if image_fetcher is not None:
            self.fetcher = image_fetcher
        else:
            self.fetcher = BingImageFetcher(
                cache_dir=_resolve_path(
                    bing_cfg.get("cache_dir", "data/ref_cache"), self.base_dir
                ),
                endpoint=bing_cfg.get("endpoint", "https://cn.bing.com/images/async"),
                fallback_endpoint=bing_cfg.get(
                    "fallback_endpoint", "https://www.bing.com/images/async"
                ),
                max_results=self.max_bing_results,
                download_workers=int(bing_cfg.get("download_workers", 6)),
                timeout_sec=int(bing_cfg.get("timeout_sec", 15)),
                min_edge_px=int(bing_cfg.get("min_edge_px", 64)),
                min_aspect=float(bing_cfg.get("min_aspect", 0.30)),
                max_aspect=float(bing_cfg.get("max_aspect", 3.30)),
            )

    def _rerank_bing_results(
        self, img_feat: np.ndarray, bing_items: List[BingImageResult]
    ) -> Tuple[List[Dict[str, Any]], Optional[np.ndarray]]:
        """Batch-encode Bing reference thumbnails and sort descending by CLIP image-image sim."""
        valid_items = [it for it in bing_items if it.image_path.is_file()]
        if not valid_items:
            return [], None

        ref_feats = self.fast.engine.encode_images([it.image_path for it in valid_items])
        sims = (ref_feats @ img_feat).astype(np.float32)
        order = np.argsort(-sims, kind="stable")

        ranked: List[Dict[str, Any]] = []
        for pos in order:
            idx = int(pos)
            it = valid_items[idx]
            ranked.append(
                {
                    "title": it.title,
                    "vis_sim": round(float(sims[idx]), 4),
                    "image_path": str(it.image_path),
                    "source_url": it.source_url,
                }
            )

        top_ref_feat = ref_feats[int(order[0])]
        return ranked, top_ref_feat

    def classify(
        self,
        image_path: Union[str, Path],
        enable_slow_path: bool = True,
        update_memory: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run open-world classification with 1-search Bing rerank and anti-hallucination fallback."""
        t_start = time.perf_counter()
        img_path = Path(image_path)
        img_feat, base_res = self.fast._classify_with_feature(img_path)
        fast_ms = float(base_res["latency_ms"])

        base_res.update(
            {
                "clues": None,
                "ranked_refs": [],
                "best_vis_sim": base_res["memory_sim"],
                "best_ref_path": None,
                "name_reason": "",
                "fallback_used": False,
                "slow_error": None,
                "timing_ms": {
                    "fast_ms": round(fast_ms, 2),
                    "glm_clues_ms": 0.0,
                    "bing_search_ms": 0.0,
                    "clip_rerank_ms": 0.0,
                    "glm_name_ms": 0.0,
                    "total_ms": round(fast_ms, 2),
                },
            }
        )

        if base_res["route"] in ("MEMORY_HIT", "FAST_PATH_ID") or not enable_slow_path:
            return base_res

        # Slow Step 1: GLM multimodal clue extraction (no web_search)
        t_clues = time.perf_counter()
        clues: Optional[VisualClues] = None
        try:
            clues = self.glm.extract_visual_clues(img_path)
        except Exception as exc:
            glm_clues_ms = (time.perf_counter() - t_clues) * 1000.0
            total_ms = (time.perf_counter() - t_start) * 1000.0
            base_res.update(
                {
                    "route": "SLOW_PATH_FALLBACK",
                    "label_zh": "未知类别",
                    "label_en": "unknown",
                    "fallback_used": True,
                    "slow_error": str(exc),
                    "timing_ms": {
                        "fast_ms": round(fast_ms, 2),
                        "glm_clues_ms": round(glm_clues_ms, 2),
                        "bing_search_ms": 0.0,
                        "clip_rerank_ms": 0.0,
                        "glm_name_ms": 0.0,
                        "total_ms": round(total_ms, 2),
                    },
                    "latency_ms": round(total_ms, 2),
                }
            )
            return base_res
        glm_clues_ms = (time.perf_counter() - t_clues) * 1000.0

        # Slow Step 2: Strictly 1 Bing Image+Title search
        t_bing = time.perf_counter()
        try:
            bing_items = self.fetcher.search_with_titles(
                clues.search_query, max_results=self.max_bing_results
            )
        except Exception as exc:
            bing_items = []
            base_res["slow_error"] = str(exc)
        bing_search_ms = (time.perf_counter() - t_bing) * 1000.0

        # Slow Step 3: Batch CLIP Image-to-Image rerank
        t_clip = time.perf_counter()
        ranked_refs, top_ref_feat = self._rerank_bing_results(img_feat, bing_items)
        clip_rerank_ms = (time.perf_counter() - t_clip) * 1000.0

        top_vis_sim = ranked_refs[0]["vis_sim"] if ranked_refs else None
        best_ref_path = ranked_refs[0]["image_path"] if ranked_refs else None

        glm_name_ms = 0.0
        name_reason = ""
        if top_vis_sim is not None and top_vis_sim >= self.tau_vis:
            top_matches = [
                r for r in ranked_refs if r["vis_sim"] >= self.tau_vis
            ][: self.top_k_titles]
            t_name = time.perf_counter()
            try:
                synth = self.glm.synthesize_name_from_titles(clues, top_matches)
                label_zh = synth["name_zh"]
                label_en = synth["name_en"]
                name_reason = synth.get("brief_reason", "")
                route = "SLOW_PATH_VERIFIED"
                fallback_used = False
            except Exception as exc:
                base_res["slow_error"] = str(exc)
                fallback_name = clues.fallback_category or "未知类别"
                label_zh = fallback_name
                label_en = fallback_name
                route = "SLOW_PATH_FALLBACK"
                fallback_used = True
            glm_name_ms = (time.perf_counter() - t_name) * 1000.0

            if route == "SLOW_PATH_VERIFIED":
                should_save = (
                    self.auto_update_memory if update_memory is None else bool(update_memory)
                )
                if should_save and top_ref_feat is not None:
                    proto = _l2_normalize_np(0.5 * img_feat + 0.5 * top_ref_feat)
                    self.fast.engine.add_to_visual_memory(
                        proto,
                        label_en=label_en,
                        label_zh=label_zh,
                        extra={
                            "source": "slow_path_verified",
                            "best_ref": best_ref_path,
                            "vis_sim": top_vis_sim,
                        },
                    )
                    if self.fast.engine.visual_memory_path is not None:
                        self.fast.engine.save_visual_memory()
        else:
            route = "SLOW_PATH_FALLBACK"
            fallback_name = clues.fallback_category or "未知类别"
            label_zh = fallback_name
            label_en = fallback_name
            fallback_used = True

        total_ms = (time.perf_counter() - t_start) * 1000.0
        base_res.update(
            {
                "route": route,
                "label_zh": label_zh,
                "label_en": label_en,
                "clues": {
                    "visual_desc": clues.visual_desc,
                    "ocr_text": clues.ocr_text,
                    "search_query": clues.search_query,
                    "fallback_category": clues.fallback_category,
                },
                "ranked_refs": ranked_refs,
                "best_vis_sim": top_vis_sim,
                "best_ref_path": best_ref_path,
                "name_reason": name_reason,
                "fallback_used": fallback_used,
                "timing_ms": {
                    "fast_ms": round(fast_ms, 2),
                    "glm_clues_ms": round(glm_clues_ms, 2),
                    "bing_search_ms": round(bing_search_ms, 2),
                    "clip_rerank_ms": round(clip_rerank_ms, 2),
                    "glm_name_ms": round(glm_name_ms, 2),
                    "total_ms": round(total_ms, 2),
                },
                "latency_ms": round(total_ms, 2),
            }
        )
        return base_res
