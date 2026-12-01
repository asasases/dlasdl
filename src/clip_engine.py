"""CLIP backbone wrapper and online visual memory manager."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from src.clip_backbone import clip as clip_lib


def _l2_normalize_np(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    norm = np.maximum(norm, 1e-12)
    return (vec / norm).astype(np.float32)


class CLIPEngine:
    """Wrapper around OpenAI/VadCLIP ViT-B/16 with float32-safe encoding and visual memory."""

    def __init__(
        self,
        model_name: str = "ViT-B/16",
        device: str = "auto",
        cache_dir: Optional[Union[str, Path]] = None,
        visual_memory_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        download_root = str(cache_dir) if cache_dir is not None else None
        self.model, self.preprocess = clip_lib.load(
            model_name,
            device=self.device,
            jit=False,
            download_root=download_root,
        )
        self.model.eval()

        # Detect whether the underlying CLIP class uses VadCLIP's 2-arg encode_text(text, token)
        encode_text_params = inspect.signature(self.model.encode_text).parameters
        self._vadclip_text_mode = (
            hasattr(self.model, "encode_token") and len(encode_text_params) >= 2
        )

        # Infer embedding dimension from text_projection
        if hasattr(self.model, "text_projection") and self.model.text_projection is not None:
            self.embed_dim = int(self.model.text_projection.shape[1])
        else:
            self.embed_dim = 512

        self.visual_memory_path: Optional[Path] = (
            Path(visual_memory_path) if visual_memory_path is not None else None
        )
        self.memory_embeddings: np.ndarray = np.zeros((0, self.embed_dim), dtype=np.float32)
        self.memory_metadata: List[Dict[str, Any]] = []

        if self.visual_memory_path is not None and self.visual_memory_path.is_file():
            self.load_visual_memory(self.visual_memory_path)

    def encode_image(self, image: Union[str, Path, Image.Image]) -> np.ndarray:
        """Encode a single image into a unit-normalized float32 vector of shape (D,)."""
        if isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            with Image.open(image) as img:
                pil_img = img.convert("RGB")

        image_tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_image(image_tensor).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.squeeze(0).cpu().numpy().astype(np.float32)

    def encode_images(
        self,
        images: List[Union[str, Path, Image.Image]],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Batch-encode images into unit-normalized float32 vectors of shape (N, D)."""
        if not images:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        tensors: List[torch.Tensor] = []
        for item in images:
            if isinstance(item, Image.Image):
                pil_img = item.convert("RGB")
            else:
                with Image.open(item) as img:
                    pil_img = img.convert("RGB")
            tensors.append(self.preprocess(pil_img))

        all_feats: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(tensors), batch_size):
                batch_tensor = torch.stack(tensors[start : start + batch_size], dim=0).to(
                    self.device
                )
                feats = self.model.encode_image(batch_tensor).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                all_feats.append(feats.cpu().numpy().astype(np.float32))

        return np.concatenate(all_feats, axis=0).astype(np.float32)

    def encode_texts(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        """Encode a list of text prompts into unit-normalized float32 vectors of shape (N, D)."""
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        all_feats: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                tokens = clip_lib.tokenize(batch, truncate=True).to(self.device)
                if self._vadclip_text_mode:
                    token_embeds = self.model.encode_token(tokens)
                    feats = self.model.encode_text(token_embeds, tokens)
                else:
                    feats = self.model.encode_text(tokens)
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                all_feats.append(feats.cpu().numpy().astype(np.float32))

        return np.concatenate(all_feats, axis=0).astype(np.float32)

    @staticmethod
    def compute_similarities(image_feat: np.ndarray, text_feats: np.ndarray) -> np.ndarray:
        """Compute cosine similarities between one image vector (D,) and N vectors (N, D)."""
        if text_feats.shape[0] == 0:
            return np.zeros((0,), dtype=np.float32)
        return (text_feats @ image_feat).astype(np.float32)

    def query_visual_memory(
        self, image_feat: np.ndarray, threshold: float = 0.80
    ) -> Optional[Dict[str, Any]]:
        """Query local visual prototype memory for previously discovered categories."""
        if self.memory_embeddings.shape[0] == 0:
            return None

        feat = _l2_normalize_np(np.asarray(image_feat, dtype=np.float32).reshape(-1))
        sims = (self.memory_embeddings @ feat).astype(np.float32)
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < threshold:
            return None

        entry = dict(self.memory_metadata[best_idx])
        entry["similarity"] = best_sim
        entry["memory_idx"] = best_idx
        return entry

    def add_to_visual_memory(
        self,
        image_feat: np.ndarray,
        label_en: str,
        label_zh: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a normalized visual prototype and its label metadata to in-memory cache."""
        feat = _l2_normalize_np(np.asarray(image_feat, dtype=np.float32).reshape(1, -1))
        if feat.shape[1] != self.embed_dim:
            raise ValueError(
                f"Expected feature dim {self.embed_dim}, got {feat.shape[1]}"
            )

        self.memory_embeddings = (
            feat
            if self.memory_embeddings.shape[0] == 0
            else np.concatenate([self.memory_embeddings, feat], axis=0)
        )
        self.memory_metadata.append(
            {
                "label_en": label_en,
                "label_zh": label_zh,
                "extra": extra or {},
            }
        )

    def save_visual_memory(self, path: Optional[Union[str, Path]] = None) -> None:
        """Persist visual memory embeddings and JSON metadata to an .npz archive."""
        target = Path(path) if path is not None else self.visual_memory_path
        if target is None:
            raise ValueError("No path specified for saving visual memory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(self.memory_metadata, ensure_ascii=False)
        np.savez(
            target,
            embeddings=self.memory_embeddings.astype(np.float32),
            metadata_json=np.array(meta_json),
        )

    def load_visual_memory(self, path: Union[str, Path]) -> None:
        """Load visual memory embeddings and JSON metadata from an .npz archive."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Visual memory archive not found: {src}")

        with np.load(src, allow_pickle=False) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            meta_raw = str(data["metadata_json"].item())
            metadata = json.loads(meta_raw)

        if embeddings.ndim != 2 or embeddings.shape[1] != self.embed_dim:
            raise ValueError(
                f"Invalid memory embeddings shape {embeddings.shape}, expected (*, {self.embed_dim})"
            )
        if len(metadata) != embeddings.shape[0]:
            raise ValueError("Mismatch between memory embeddings count and metadata entries.")

        self.memory_embeddings = _l2_normalize_np(embeddings) if embeddings.shape[0] > 0 else embeddings
        self.memory_metadata = metadata
