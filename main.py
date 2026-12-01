"""Open-World CLIP Classification CLI (1-Search Bing Rerank Architecture)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import FastPathClassifier, OpenWorldClassifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _collect_images(target: Path) -> List[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        return [
            p
            for p in sorted(target.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    raise FileNotFoundError(f"Input path does not exist: {target}")


def _format_label(r: Dict[str, Any]) -> str:
    zh = r.get("label_zh", "")
    en = r.get("label_en", "")
    if zh and en and zh != en:
        return f"{zh} ({en})"
    return zh or en or "-"


def _render_results(results: List[Dict[str, Any]], device: str, fast_only: bool) -> None:
    console = Console()
    mode_tag = (
        "Fast-Only (Phase 1+2)"
        if fast_only
        else "1-Search Pipeline (CLIP+OOD+GLM线索+单次Bing+CLIP精排)"
    )
    table = Table(title=f"开放世界图像分类结果 [{mode_tag}] (Device: {device})")
    table.add_column("文件", style="cyan", no_wrap=True)
    table.add_column("路由", style="bold")
    table.add_column("最终类别", style="green")
    table.add_column("S_max", justify="right")
    table.add_column("Score_ID", justify="right")
    table.add_column("Vis_Sim", justify="right")
    table.add_column("耗时(ms)", justify="right")

    route_styles = {
        "MEMORY_HIT": "[magenta]MEMORY_HIT[/magenta]",
        "FAST_PATH_ID": "[green]FAST_PATH_ID[/green]",
        "OOD_INTERCEPTED": "[yellow]OOD_INTERCEPTED[/yellow]",
        "SLOW_PATH_VERIFIED": "[bold cyan]SLOW_PATH_VERIFIED[/bold cyan]",
        "SLOW_PATH_FALLBACK": "[red]SLOW_PATH_FALLBACK[/red]",
    }

    for r in results:
        route = r["route"]
        route_str = route_styles.get(route, route)
        pred_str = _format_label(r)
        if route == "SLOW_PATH_FALLBACK":
            pred_str = f"[兜底] {pred_str}"
        elif route == "OOD_INTERCEPTED":
            top1 = r["topk"][0] if r.get("topk") else {}
            pred_str = f"{pred_str} (Top1参考: {top1.get('zh', '')}/{top1.get('en', '')})"

        vis_sim = r.get("best_vis_sim")
        vis_str = f"{vis_sim:.4f}" if isinstance(vis_sim, (int, float)) else "-"

        table.add_row(
            r["filename"],
            route_str,
            pred_str,
            f"{r['s_max']:.4f}",
            f"{r['score_id']:.4f}",
            vis_str,
            f"{r['latency_ms']:.1f}",
        )

    console.print(table)

    for r in results:
        if r["route"] not in ("SLOW_PATH_VERIFIED", "SLOW_PATH_FALLBACK"):
            continue

        lines: List[str] = []
        clues = r.get("clues") or {}
        if clues:
            lines.append(f"[bold]OCR 文字:[/bold] {clues.get('ocr_text') or '(无)'}")
            lines.append(f"[bold]客观描述:[/bold] {clues.get('visual_desc') or '-'}")
            lines.append(f"[bold]Bing 单次图文联搜词:[/bold] {clues.get('search_query') or '-'}")
            lines.append(f"[bold]兜底大类:[/bold] {clues.get('fallback_category') or '-'}")

        if r.get("name_reason"):
            lines.append(f"[bold]定名依据:[/bold] {r['name_reason']}")

        if r.get("slow_error"):
            lines.append(f"[red][bold]慢路异常:[/bold] {r['slow_error']}[/red]")

        refs = r.get("ranked_refs") or []
        if refs:
            lines.append("[bold]CLIP 图-图精排 Top-5 参考图与网页标题:[/bold]")
            for idx, ref in enumerate(refs[:5], start=1):
                title = ref.get("title") or "(无标题)"
                lines.append(f"  {idx}. Vis_Sim={ref['vis_sim']:.4f} | {title}")

        t = r.get("timing_ms") or {}
        lines.append(
            "[dim]耗时拆分: "
            f"fast={t.get('fast_ms', 0):.1f}ms, "
            f"glm_clues={t.get('glm_clues_ms', 0):.1f}ms, "
            f"bing_1search={t.get('bing_search_ms', 0):.1f}ms, "
            f"clip_rerank={t.get('clip_rerank_ms', 0):.1f}ms, "
            f"glm_name={t.get('glm_name_ms', 0):.1f}ms[/dim]"
        )
        console.print(Panel("\n".join(lines), title=f"慢通道详情: {r['filename']}", border_style="blue"))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Open-World CLIP Classifier (1-Search Architecture)")
    parser.add_argument("--image", required=True, help="Path to an image file or directory of images")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument("--save-json", default=None, help="Optional path to export JSON results")
    parser.add_argument(
        "--fast-only",
        action="store_true",
        help="Disable slow path; run Phase 1+2 OOD gate only",
    )
    parser.add_argument(
        "--no-memory-save",
        action="store_true",
        help="Do not persist verified slow-path prototypes to visual_memory.npz",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    image_paths = _collect_images(Path(args.image))
    if not image_paths:
        print(f"No images found under {args.image}")
        return 1

    classifier = OpenWorldClassifier(config_path=args.config)
    results = [
        classifier.classify(
            p,
            enable_slow_path=not args.fast_only,
            update_memory=False if args.no_memory_save else None,
        )
        for p in image_paths
    ]
    _render_results(results, device=classifier.fast.engine.device, fast_only=args.fast_only)

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return 0


__all__ = ["FastPathClassifier", "OpenWorldClassifier", "main", "parse_args"]


if __name__ == "__main__":
    raise SystemExit(main())
