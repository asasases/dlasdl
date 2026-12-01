"""Prepare and run a clean 100-image open-world evaluation (50 known + 50 ImageNet-O unknown)."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.image_fetcher import BingImageFetcher
from src.pipeline import OpenWorldClassifier

IMAGENET_O_DIR = Path(r"E:\pythonAiAll\dataCollections\imagenet-o")
EVAL_DIR = Path(r"E:\pythonAiAll\dataCollections\eval_100")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_imagenet_o_labels(readme_path: Path) -> Dict[str, str]:
    """Parse WordNet synset ID -> misled class name recorded in ImageNet-O README.txt."""
    mapping: Dict[str, str] = {}
    for raw_line in readme_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].startswith("n") and parts[0][1:].isdigit():
            mapping[parts[0]] = parts[1].strip()
    return mapping


def _list_images(folder: Path) -> List[Path]:
    return [
        p
        for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]


def prepare_dataset(
    eval_dir: Path = EVAL_DIR,
    imagenet_o_dir: Path = IMAGENET_O_DIR,
    seed: int = 42,
    n_id: int = 50,
    n_ood: int = 50,
) -> Path:
    """Assemble 50 genuine known-class images + 50 ImageNet-O OOD images."""
    rng = random.Random(seed)
    known_dir = eval_dir / "known"
    unknown_dir = eval_dir / "unknown"
    tmp_cache = eval_dir / "_fetch_tmp"

    # Preserve existing id_real_* downloads when available to avoid unnecessary re-fetching
    existing_by_en: Dict[str, Path] = {}
    if known_dir.exists():
        for p in known_dir.iterdir():
            if p.is_file() and p.name.startswith("id_real_"):
                # id_real_XX_name.jpg
                parts = p.stem.split("_", 3)
                if len(parts) == 4:
                    existing_by_en[parts[3].replace("_", " ")] = p

    known_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old id_adv_* files from prior split
    for p in list(known_dir.iterdir()):
        if p.is_file() and p.name.startswith("id_adv_"):
            p.unlink()

    if unknown_dir.exists():
        shutil.rmtree(unknown_dir, ignore_errors=True)
    unknown_dir.mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "data" / "known_classes.json", "r", encoding="utf-8") as f:
        known_classes: List[Dict[str, Any]] = json.load(f)

    shuffled_known = list(known_classes)
    rng.shuffle(shuffled_known)

    fetcher = BingImageFetcher(
        cache_dir=tmp_cache,
        max_results=3,
        download_workers=4,
        timeout_sec=15,
        min_edge_px=128,
    )

    manifest: List[Dict[str, Any]] = []
    id_count = 0
    for item in shuffled_known:
        if id_count >= n_id:
            break
        en = item["en"]
        zh = item.get("zh", "")
        slug = en.replace(" ", "_")

        if en in existing_by_en and existing_by_en[en].is_file():
            dst_path = existing_by_en[en]
            source_tag = "cached_bing_id"
        else:
            refs = []
            used_q = ""
            for q in (f"{en} real life photo", f"{en} photography", en):
                refs = fetcher.search_with_titles(q, max_results=2)
                if refs:
                    used_q = q
                    break
            if not refs:
                print(f"[WARN] Failed to fetch known class {en}, skipping to next class")
                continue
            dst_path = known_dir / f"id_real_{id_count:02d}_{slug}.jpg"
            shutil.copy2(refs[0].image_path, dst_path)
            source_tag = f"bing:{used_q}"

        manifest.append(
            {
                "split": "id_known",
                "is_ood_gt": False,
                "gt_en": en,
                "gt_zh": zh,
                "source": source_tag,
                "path": str(dst_path),
            }
        )
        id_count += 1

    if tmp_cache.exists():
        shutil.rmtree(tmp_cache, ignore_errors=True)

    # 50 OOD images from ImageNet-O (Note: synset name in ImageNet-O is ResNet-50's false guess, all 2000 images are true OOD)
    synset_labels = parse_imagenet_o_labels(imagenet_o_dir / "README.txt")
    all_synsets = sorted(synset_labels.keys())
    chosen_ood = rng.sample(all_synsets, min(n_ood, len(all_synsets)))

    for idx, synset in enumerate(chosen_ood):
        imgs = _list_images(imagenet_o_dir / synset)
        src = rng.choice(imgs)
        misled_en = synset_labels[synset]
        slug = misled_en.replace(" ", "_").replace("/", "_")[:28]
        dst_path = unknown_dir / f"ood_{idx:02d}_{synset}_{slug}{src.suffix.lower()}"
        shutil.copy2(src, dst_path)
        manifest.append(
            {
                "split": "ood_imagenet_o",
                "is_ood_gt": True,
                "gt_en": misled_en,
                "gt_zh": "",
                "source": f"imagenet-o/{synset}/{src.name}",
                "path": str(dst_path),
            }
        )

    manifest_path = eval_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"Prepared clean dataset -> {eval_dir} | id={id_count}, ood={len(chosen_ood)}, total={len(manifest)}")
    return manifest_path


def _compute_routing_metrics(y_true_ood: List[int], pred_ood: List[bool], scores_id: List[float]) -> Dict[str, Any]:
    n_id = sum(1 for y in y_true_ood if y == 0)
    n_ood = sum(1 for y in y_true_ood if y == 1)
    ood_tp = sum(1 for y, p in zip(y_true_ood, pred_ood) if y == 1 and p)
    id_fp = sum(1 for y, p in zip(y_true_ood, pred_ood) if y == 0 and p)
    correct_route = sum(1 for y, p in zip(y_true_ood, pred_ood) if (y == 1) == p)

    auroc = float(roc_auc_score(y_true_ood, [-s for s in scores_id]))
    return {
        "ood_recall": round(ood_tp / max(1, n_ood), 4),
        "id_fpr": round(id_fp / max(1, n_id), 4),
        "route_acc": round(correct_route / max(1, len(y_true_ood)), 4),
        "auroc": round(auroc, 4),
        "ood_tp": ood_tp,
        "n_ood": n_ood,
        "id_fp": id_fp,
        "n_id": n_id,
    }


def run_evaluation(
    manifest_path: Path = EVAL_DIR / "manifest.json",
    slow_sample_n: int = 10,
    report_path: Path = PROJECT_ROOT / "outputs" / "eval_100_report.json",
    seed: int = 42,
) -> None:
    """Run Stage 1 OOD routing benchmark on 100 images and Stage 2 slow-path demo on OOD subset."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest: List[Dict[str, Any]] = json.load(f)

    clf = OpenWorldClassifier(config_path=PROJECT_ROOT / "config.yaml")
    # Clear runtime memory buffer during benchmark evaluation
    feat_dim = clf.fast.engine.memory_embeddings.shape[1] if clf.fast.engine.memory_embeddings.ndim == 2 else 512
    clf.fast.engine.memory_embeddings = np.zeros((0, feat_dim), dtype=np.float32)
    clf.fast.engine.memory_metadata = []

    tau_sim = clf.fast.gate.tau_sim
    fast_rows: List[Dict[str, Any]] = []
    for item in manifest:
        res = clf.classify(item["path"], enable_slow_path=False, update_memory=False)
        fast_rows.append(
            {
                **item,
                "route": res["route"],
                "pred_en": res["topk"][0]["en"] if res.get("topk") else res["label_en"],
                "pred_zh": res["topk"][0]["zh"] if res.get("topk") else res["label_zh"],
                "is_ood_pred": bool(res["is_ood"]),
                "smax_only_ood": bool(res["s_max"] < tau_sim),
                "s_max": res["s_max"],
                "score_id": res["score_id"],
                "h_norm": res["h_norm"],
                "margin": res["margin"],
                "reasons": res["reasons"],
                "latency_ms": res["latency_ms"],
            }
        )

    y_ood = [1 if r["is_ood_gt"] else 0 for r in fast_rows]
    metrics_smax = _compute_routing_metrics(
        y_ood, [r["smax_only_ood"] for r in fast_rows], [r["s_max"] for r in fast_rows]
    )
    metrics_ours = _compute_routing_metrics(
        y_ood, [r["is_ood_pred"] for r in fast_rows], [r["score_id"] for r in fast_rows]
    )

    id_rows = [r for r in fast_rows if not r["is_ood_gt"]]
    ood_rows = [r for r in fast_rows if r["is_ood_gt"]]
    id_top1_acc = sum(1 for r in id_rows if r["pred_en"].lower() == r["gt_en"].lower()) / max(1, len(id_rows))
    id_pass_acc = sum(
        1 for r in id_rows if not r["is_ood_pred"] and r["pred_en"].lower() == r["gt_en"].lower()
    ) / max(1, len(id_rows))
    avg_fast_ms = sum(r["latency_ms"] for r in fast_rows) / max(1, len(fast_rows))

    console = Console()
    t1 = Table(title=f"Stage 1: 100-Image OOD Gate Benchmark (N={len(fast_rows)}, Avg Fast={avg_fast_ms:.1f}ms)")
    t1.add_column("Method")
    t1.add_column("OOD Recall (Intercept)", justify="right")
    t1.add_column("ID False Intercept (FPR)", justify="right")
    t1.add_column("Routing Acc", justify="right")
    t1.add_column("AUROC", justify="right")
    t1.add_row(
        f"Baseline (S_max < {tau_sim:.2f})",
        f"{metrics_smax['ood_tp']}/{metrics_smax['n_ood']} ({metrics_smax['ood_recall']*100:.1f}%)",
        f"{metrics_smax['id_fp']}/{metrics_smax['n_id']} ({metrics_smax['id_fpr']*100:.1f}%)",
        f"{metrics_smax['route_acc']*100:.1f}%",
        f"{metrics_smax['auroc']:.4f}",
    )
    t1.add_row(
        "Ours (NegLabel + Multi-Signal Gate)",
        f"{metrics_ours['ood_tp']}/{metrics_ours['n_ood']} ({metrics_ours['ood_recall']*100:.1f}%)",
        f"{metrics_ours['id_fp']}/{metrics_ours['n_id']} ({metrics_ours['id_fpr']*100:.1f}%)",
        f"{metrics_ours['route_acc']*100:.1f}%",
        f"{metrics_ours['auroc']:.4f}",
    )
    console.print(t1)
    console.print(
        f"Known Classes (N={len(id_rows)}): CLIP Top1 Acc={id_top1_acc*100:.1f}%, Fast-Path Pass&Correct={id_pass_acc*100:.1f}%"
    )

    slow_results: List[Dict[str, Any]] = []
    if slow_sample_n != 0:
        if slow_sample_n < 0:
            # Run ALL intercepted images (both intercepted OOD and intercepted ID)
            chosen_slow = [r for r in fast_rows if r["is_ood_pred"]]
            report_path = PROJECT_ROOT / "outputs" / "eval_100_full_report.json"
        else:
            intercepted_ood = [r for r in ood_rows if r["is_ood_pred"]]
            rng = random.Random(seed)
            chosen_slow = rng.sample(intercepted_ood, min(slow_sample_n, len(intercepted_ood)))

        progress_path = PROJECT_ROOT / "outputs" / "eval_100_full_progress.jsonl"
        cached_by_path: Dict[str, Dict[str, Any]] = {}
        # Reuse already-completed 10 slow results and any checkpointed JSONL records
        prior_report = PROJECT_ROOT / "outputs" / "eval_100_report.json"
        if slow_sample_n < 0 and prior_report.is_file():
            try:
                prior = json.loads(prior_report.read_text(encoding="utf-8"))
                for rec in prior.get("slow_results", []):
                    if rec.get("image") and not rec.get("slow_error"):
                        cached_by_path[rec["image"]] = rec
            except Exception:
                pass
        if slow_sample_n < 0 and progress_path.is_file():
            for line in progress_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("image") and not rec.get("slow_error"):
                        cached_by_path[rec["image"]] = rec

        t2 = Table(title=f"Stage 2: End-to-End 1-Search Slow Path (N={len(chosen_slow)})")
        t2.add_column("Split")
        t2.add_column("File")
        t2.add_column("CLIP Fast Guess")
        t2.add_column("Route")
        t2.add_column("Vis_Sim", justify="right")
        t2.add_column("Our Prediction")
        t2.add_column("Latency(s)", justify="right")

        progress_path.parent.mkdir(parents=True, exist_ok=True)
        for idx, item in enumerate(chosen_slow, 1):
            if item["path"] in cached_by_path:
                full_res = cached_by_path[item["path"]]
                src_tag = "cached"
            else:
                full_res = clf.classify(item["path"], enable_slow_path=True, update_memory=False)
                full_res = {"split": item["split"], "gt_en": item["gt_en"], "gt_zh": item.get("gt_zh", ""), **full_res}
                if slow_sample_n < 0:
                    with open(progress_path, "a", encoding="utf-8") as pf:
                        pf.write(json.dumps(full_res, ensure_ascii=False) + "\n")
                src_tag = "live"

            slow_results.append(full_res)
            vis = f"{full_res['best_vis_sim']:.4f}" if isinstance(full_res.get("best_vis_sim"), float) else "-"
            pred_disp = f"{full_res['label_zh']} ({full_res['label_en']})"
            if full_res["route"] == "SLOW_PATH_FALLBACK":
                pred_disp = f"[兜底] {full_res['label_zh']}"
            print(
                f"[{idx}/{len(chosen_slow)} {src_tag}] {item['split']} | {Path(item['path']).name[:28]} -> "
                f"{full_res['route']} | vis={vis} | {full_res['label_zh']}",
                flush=True,
            )
            t2.add_row(
                item["split"],
                Path(item["path"]).name[:22],
                f"{item['pred_en']} ({item['s_max']:.2f})",
                full_res["route"],
                vis,
                pred_disp,
                f"{full_res['latency_ms']/1000.0:.1f}",
            )
        console.print(t2)

    report = {
        "summary": {
            "total_images": len(fast_rows),
            "id_count": len(id_rows),
            "ood_count": len(ood_rows),
            "avg_fast_ms": round(avg_fast_ms, 2),
            "id_top1_acc": round(id_top1_acc, 4),
            "id_fast_pass_acc": round(id_pass_acc, 4),
            "baseline_smax": metrics_smax,
            "ours_ood_gate": metrics_ours,
        },
        "fast_rows": fast_rows,
        "slow_results": slow_results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Saved report -> {report_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare and evaluate a clean 100-image benchmark.")
    ap.add_argument("--prepare", action="store_true", help="Build E:\\pythonAiAll\\dataCollections\\eval_100")
    ap.add_argument("--run", action="store_true", help="Run evaluation on eval_100 manifest")
    ap.add_argument("--slow-n", type=int, default=10, help="Number of OOD samples for full slow path (-1 for ALL intercepted)")
    args = ap.parse_args()

    if args.prepare:
        prepare_dataset()
    if args.run:
        run_evaluation(slow_sample_n=args.slow_n)
    if not args.prepare and not args.run:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
