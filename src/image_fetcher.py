"""Module 3 (Part B): Single-query Bing Image+Title fetcher with concurrent downloads & local cache."""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import requests
from PIL import Image

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

_IUSC_DOUBLE_RE = re.compile(r'\bm="(\{[^"]+\})"')
_IUSC_SINGLE_RE = re.compile(r"\bm='(\{[^']+\})'")
_BING_HIGHLIGHT_RE = re.compile(r"[\ue000-\ue005]")


@dataclass
class BingImageResult:
    """Single Bing image search result pairing a cached thumbnail with its webpage title."""

    title: str
    image_path: Path
    source_url: str
    turl: str = ""
    murl: str = ""


def _clean_bing_title(raw_title: str) -> str:
    text = html.unescape(str(raw_title or ""))
    text = _BING_HIGHLIGHT_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_bing_image_items(html_text: str) -> List[Dict[str, str]]:
    """Extract deduplicated {turl, murl, title, purl} dicts from Bing images async HTML."""
    raw_matches = _IUSC_DOUBLE_RE.findall(html_text) + _IUSC_SINGLE_RE.findall(html_text)
    items: List[Dict[str, str]] = []
    seen = set()

    for raw_json in raw_matches:
        unescaped = html.unescape(raw_json)
        try:
            meta = json.loads(unescaped)
        except json.JSONDecodeError:
            continue
        if not isinstance(meta, dict):
            continue

        turl = str(meta.get("turl", "")).strip()
        murl = str(meta.get("murl", "")).strip()
        if not turl and not murl:
            continue

        key = (turl, murl)
        if key in seen:
            continue
        seen.add(key)

        raw_title = meta.get("t") or meta.get("desc") or ""
        title = _clean_bing_title(str(raw_title))
        purl = str(meta.get("purl", "")).strip()
        items.append({"turl": turl, "murl": murl, "title": title, "purl": purl})

    return items


def parse_bing_image_urls(html_text: str) -> List[Tuple[str, str]]:
    """Backward-compatible helper returning (turl, murl) pairs."""
    return [(it["turl"], it["murl"]) for it in parse_bing_image_items(html_text)]


def validate_and_normalize_image(
    raw_bytes: bytes,
    min_edge_px: int = 64,
    min_aspect: float = 0.30,
    max_aspect: float = 3.30,
) -> Optional[Image.Image]:
    """Decode bytes into RGB PIL Image and reject corrupted, tiny, banner, or solid images."""
    if not raw_bytes:
        return None
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
    except Exception:
        return None

    w, h = rgb.size
    if min(w, h) < min_edge_px:
        return None

    aspect = w / float(h)
    if aspect < min_aspect or aspect > max_aspect:
        return None

    arr = np.asarray(rgb, dtype=np.float32)
    if float(np.std(arr)) < 8.0:
        return None

    return rgb


def _safe_cache_dirname(query: str) -> str:
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", query.strip()).strip("_")
    slug = slug[:40] or "query"
    digest = hashlib.sha1(query.strip().encode("utf-8")).hexdigest()[:10]
    return f"{slug}_{digest}"


class BingImageFetcher:
    """Single-query Bing image+title fetcher with concurrent thumbnail downloads & disk cache."""

    def __init__(
        self,
        cache_dir: Union[str, Path] = "data/ref_cache",
        endpoint: str = "https://cn.bing.com/images/async",
        fallback_endpoint: str = "https://www.bing.com/images/async",
        max_results: int = 10,
        download_workers: int = 6,
        refs_per_candidate: Optional[int] = None,
        timeout_sec: int = 15,
        min_edge_px: int = 64,
        min_aspect: float = 0.30,
        max_aspect: float = 3.30,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.endpoint = endpoint
        self.fallback_endpoint = fallback_endpoint
        self.max_results = int(refs_per_candidate if refs_per_candidate is not None else max_results)
        self.download_workers = max(1, int(download_workers))
        self.timeout_sec = int(timeout_sec)
        self.min_edge_px = int(min_edge_px)
        self.min_aspect = float(min_aspect)
        self.max_aspect = float(max_aspect)

    def _query_bing_html(self, query: str) -> str:
        params = {"q": query, "first": 1, "count": 25, "mmasync": 1}
        endpoints = [self.endpoint]
        if self.fallback_endpoint and self.fallback_endpoint != self.endpoint:
            endpoints.append(self.fallback_endpoint)

        for ep in endpoints:
            try:
                resp = requests.get(
                    ep,
                    params=params,
                    headers=DEFAULT_HEADERS,
                    timeout=self.timeout_sec,
                )
                if resp.status_code == 200 and resp.text and parse_bing_image_items(resp.text):
                    return resp.text
            except Exception:
                continue
        return ""

    def _download_valid_image(self, url: str) -> Optional[Image.Image]:
        if not url or not url.startswith(("http://", "https://")):
            return None
        try:
            resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=self.timeout_sec)
            if resp.status_code != 200:
                return None
            return validate_and_normalize_image(
                resp.content,
                min_edge_px=self.min_edge_px,
                min_aspect=self.min_aspect,
                max_aspect=self.max_aspect,
            )
        except Exception:
            return None

    def _download_item(self, idx: int, item: Dict[str, str]) -> Tuple[int, Optional[Image.Image], Dict[str, str]]:
        img = self._download_valid_image(item["turl"])
        if img is None and item["murl"] and item["murl"] != item["turl"]:
            img = self._download_valid_image(item["murl"])
        return idx, img, item

    def _load_cached_results(self, query_dir: Path, target_count: int) -> List[BingImageResult]:
        meta_path = query_dir / "meta.json"
        if not meta_path.is_file():
            return []
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                records = json.load(f)
        except Exception:
            return []

        results: List[BingImageResult] = []
        for rec in records:
            img_path = query_dir / rec.get("filename", "")
            if img_path.is_file():
                results.append(
                    BingImageResult(
                        title=str(rec.get("title", "")),
                        image_path=img_path,
                        source_url=str(rec.get("source_url", "")),
                        turl=str(rec.get("turl", "")),
                        murl=str(rec.get("murl", "")),
                    )
                )
            if len(results) >= target_count:
                break
        return results

    def search_with_titles(
        self, query: str, max_results: Optional[int] = None
    ) -> List[BingImageResult]:
        """Perform 1 Bing image search and concurrently cache up to `max_results` images + titles."""
        query = query.strip()
        if not query:
            return []

        target_count = int(max_results) if max_results is not None else self.max_results
        if target_count <= 0:
            return []

        query_dir = self.cache_dir / _safe_cache_dirname(query)
        cached = self._load_cached_results(query_dir, target_count)
        if len(cached) >= target_count:
            return cached[:target_count]

        html_text = self._query_bing_html(query)
        if not html_text:
            return cached

        items = parse_bing_image_items(html_text)
        if not items:
            return cached

        pool_limit = min(len(items), max(target_count * 3, 18))
        candidates = items[:pool_limit]

        downloaded: List[Tuple[int, Image.Image, Dict[str, str]]] = []
        with ThreadPoolExecutor(max_workers=self.download_workers) as executor:
            futures = [
                executor.submit(self._download_item, idx, item)
                for idx, item in enumerate(candidates)
            ]
            for fut in as_completed(futures):
                idx, img, item = fut.result()
                if img is not None:
                    downloaded.append((idx, img, item))

        downloaded.sort(key=lambda x: x[0])
        if not downloaded:
            return cached

        query_dir.mkdir(parents=True, exist_ok=True)
        results: List[BingImageResult] = []
        meta_records: List[Dict[str, str]] = []

        for out_idx, (_, img, item) in enumerate(downloaded[:target_count]):
            filename = f"ref_{out_idx}.jpg"
            out_path = query_dir / filename
            img.save(out_path, format="JPEG", quality=92)
            results.append(
                BingImageResult(
                    title=item["title"],
                    image_path=out_path,
                    source_url=item["purl"] or item["murl"] or item["turl"],
                    turl=item["turl"],
                    murl=item["murl"],
                )
            )
            meta_records.append(
                {
                    "filename": filename,
                    "title": item["title"],
                    "source_url": item["purl"] or item["murl"] or item["turl"],
                    "turl": item["turl"],
                    "murl": item["murl"],
                }
            )

        with open(query_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta_records, f, ensure_ascii=False, indent=2)

        return results

    def fetch(self, query: str, count: Optional[int] = None) -> List[Path]:
        """Backward-compatible wrapper returning cached reference image paths."""
        return [res.image_path for res in self.search_with_titles(query, max_results=count)]
