"""Experiment loader and per-question case inspector for RAGMentor P6 dashboard.

Reads the standard output directory produced by course/run_experiments.py (and P1's
3219-question full evaluation runs):
  <experiments_dir>/<run_name>/
      summary.json                      (optional; auto-aggregated if missing)
      run_meta.json                     (optional display metadata)
      <config_name>/
          config.json                   (optional)
          metrics.json                  (optional if summary.json exists)
          predictions.jsonl             (optional; enables latency stats & case viewer)
"""

from functools import lru_cache
import json
import math
from pathlib import Path
import sys

COURSE_DIR = Path(__file__).resolve().parents[1]
if str(COURSE_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_DIR))

from evaluate import character_f1, normalize  # noqa: E402


CONFIG_LABELS = {
    "no_rag": "无 RAG（纯 Qwen2.5-3B）",
    "vector_top4": "纯向量检索 Top-4",
    "bm25_top4": "BM25 词法检索 Top-4",
    "hybrid_top4": "混合检索（RRF）Top-4",
    "hybrid_top1": "混合检索（RRF）Top-1",
    "hybrid_top8": "混合检索（RRF）Top-8",
    "hybrid_adaptive": "P3 向量分差选段",
    "hybrid_selected": "上下文精选（RRF 72%）",
    "adaptive_context": "上下文精选（自适应）",
    "context_select": "上下文精选（自适应）",
    "hybrid_diversify": "混合检索 + 查询多样化",
    "hybrid_rerank": "混合检索 + BGE 重排",
    "full_pipeline": "完整管线（重写 + 重排）",
    "hybrid_chunk200": "混合检索（切块 200）",
    "hybrid_chunk800": "混合检索（切块 800）",
    "lora_base_top1": "P4 微调前 Base（4-bit Top-1）",
    "lora_tuned_top1": "P4 微调后 +LoRA（4-bit Top-1）",
    "lora_base_top4": "P4 微调前 Base（4-bit Top-4）",
    "lora_tuned_top4": "P4 微调后 +LoRA（4-bit Top-4）",
}

CONFIG_ORDER = [
    "no_rag",
    "vector_top4",
    "bm25_top4",
    "hybrid_top1",
    "lora_base_top1",
    "lora_tuned_top1",
    "hybrid_selected",
    "adaptive_context",
    "context_select",
    "hybrid_top4",
    "lora_base_top4",
    "lora_tuned_top4",
    "hybrid_top8",
    "hybrid_diversify",
    "hybrid_rerank",
    "full_pipeline",
    "hybrid_chunk200",
    "hybrid_chunk800",
]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * pct / 100.0) - 1))
    return ordered[idx]


def _latency_stats(predictions):
    latencies = [
        float(row["latency_seconds"])
        for row in predictions
        if isinstance(row.get("latency_seconds"), (int, float))
    ]
    if not latencies:
        return None, None
    avg = round(sum(latencies) / len(latencies), 3)
    p95 = round(_percentile(latencies, 95), 3)
    return avg, p95


def _sort_config_names(names):
    rank = {name: i for i, name in enumerate(CONFIG_ORDER)}
    return sorted(names, key=lambda n: (rank.get(n, 999), n))


def _load_gold_index(gold_candidates):
    for candidate in gold_candidates:
        if candidate and candidate.is_file():
            records = {}
            for row in _read_jsonl(candidate):
                qid = row.get("question_id")
                if qid:
                    records[qid] = row
            if records:
                return records, candidate
    return {}, None


@lru_cache(maxsize=2)
def _group_results(path, modified_ns):
    groups = {}
    for row in _read_jsonl(path):
        groups.setdefault(row["config"], []).append(row)
    return groups


def _packed(run_dir):
    path = run_dir / "results.jsonl"
    if path.is_file() and (run_dir / "configs.json").is_file():
        return _group_results(path, path.stat().st_mtime_ns)
    return {}


class ExperimentRepository:
    """Discovers and serves real + sample experiment runs (strictly read-only)."""

    def __init__(self, search_dirs=None, gold_files=None, include_sample=True):
        self.search_dirs = [Path(d) for d in (search_dirs or []) if d]
        self.gold_files = [Path(p) for p in (gold_files or []) if p]
        self.sample_dir = Path(__file__).resolve().parent / "sample_data" / "experiments"
        self.include_sample = include_sample

    def _iter_run_roots(self):
        seen = set()
        for root in self.search_dirs:
            if not root.is_dir():
                continue
            for entry in sorted(root.iterdir()):
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                if entry.name in seen:
                    continue
                if self._looks_like_run(entry):
                    seen.add(entry.name)
                    yield entry, False
        if self.include_sample and self.sample_dir.is_dir():
            for entry in sorted(self.sample_dir.iterdir()):
                if entry.is_dir() and entry.name not in seen and self._looks_like_run(entry):
                    seen.add(entry.name)
                    yield entry, True

    @staticmethod
    def _looks_like_run(run_dir):
        if (run_dir / "summary.json").is_file():
            return True
        for child in run_dir.iterdir():
            if child.is_dir() and (
                (child / "metrics.json").is_file()
                or (child / "predictions.jsonl").is_file()
            ):
                return True
        return False

    def _resolve_run_dir(self, run_name):
        if not run_name or "/" in run_name or "\\" in run_name or ".." in run_name:
            return None, False
        for run_dir, is_sample in self._iter_run_roots():
            if run_dir.name == run_name:
                return run_dir, is_sample
        return None, False

    def _load_run_summary(self, run_dir, is_sample):
        meta = {}
        meta_path = run_dir / "run_meta.json"
        if meta_path.is_file():
            meta = _read_json(meta_path)

        summary_raw = {}
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            summary_raw = _read_json(summary_path)

        # Also pick up any per-config subdirectories not yet merged into summary.json
        for child in sorted(run_dir.iterdir()):
            if not child.is_dir():
                continue
            metrics_path = child / "metrics.json"
            if metrics_path.is_file() and child.name not in summary_raw:
                summary_raw[child.name] = _read_json(metrics_path)

        packed = _packed(run_dir)
        settings = _read_json(run_dir / "configs.json") if packed else {}
        if packed:
            meta.setdefault("title", "P1 全量评测 · 3,219 题")
            meta.setdefault("description", "固定 Top1、Top4 与首段 RRF 得分 72% 筛选对照。"
                            "题干和参考答案需加载 CMRC2018 评测包。")
        configs = []
        for name in _sort_config_names(list(summary_raw.keys())):
            metrics = dict(summary_raw[name])
            config_dir = run_dir / name
            pred_path = config_dir / "predictions.jsonl"
            cfg_path = config_dir / "config.json"
            has_predictions = pred_path.is_file() or name in packed
            avg_lat = metrics.get("avg_latency_seconds", metrics.get("mean_latency_seconds"))
            p95_lat = metrics.get("p95_latency_seconds")
            if has_predictions and (avg_lat is None or p95_lat is None):
                preds = packed.get(name) or _read_jsonl(pred_path)
                calc_avg, calc_p95 = _latency_stats(preds)
                if avg_lat is None:
                    avg_lat = calc_avg
                if p95_lat is None:
                    p95_lat = calc_p95
            cfg_detail = _read_json(cfg_path).get("config") if cfg_path.is_file() else settings.get(name, {}).get("config")
            configs.append({
                "name": name,
                "label": CONFIG_LABELS.get(name, name),
                "exact_match_percent": round(float(metrics.get("exact_match_percent", 0.0)), 2),
                "character_f1_percent": round(float(metrics.get("character_f1_percent", 0.0)), 2),
                "retrieval_hit_at_k_percent": (
                    round(float(metrics["retrieval_hit_at_k_percent"]), 2)
                    if metrics.get("retrieval_hit_at_k_percent") is not None
                    else None
                ),
                "top_k": metrics.get("top_k", 4),
                "total_questions": int(metrics.get("total_questions", 0)),
                "prediction_records": int(metrics.get("prediction_records", 0)),
                "missing_predictions": int(metrics.get("missing_predictions", 0)),
                "avg_latency_seconds": avg_lat,
                "p95_latency_seconds": p95_lat,
                "has_predictions": has_predictions,
                "config": cfg_detail,
            })

        best_f1 = max(configs, key=lambda c: c["character_f1_percent"]) if configs else None
        best_em = max(configs, key=lambda c: c["exact_match_percent"]) if configs else None
        no_rag = next((c for c in configs if c["name"] == "no_rag"), None)
        f1_gain = (
            round(best_f1["character_f1_percent"] - no_rag["character_f1_percent"], 2)
            if (best_f1 and no_rag)
            else None
        )
        total_questions = max((c["total_questions"] for c in configs), default=0)

        return {
            "run_name": run_dir.name,
            "title": meta.get("title", run_dir.name),
            "description": meta.get(
                "description",
                "真实实验产物（来自 RAGAssets/experiments）" if not is_sample else "内置基线样例数据",
            ),
            "dataset": meta.get("dataset", "CMRC2018 dev"),
            "is_sample": bool(meta.get("is_sample", is_sample)),
            "total_questions": total_questions,
            "config_count": len(configs),
            "has_case_viewer": any(c["has_predictions"] for c in configs),
            "highlights": {
                "best_em": {
                    "config": best_em["name"],
                    "label": best_em["label"],
                    "value": best_em["exact_match_percent"],
                } if best_em else None,
                "best_f1": {
                    "config": best_f1["name"],
                    "label": best_f1["label"],
                    "value": best_f1["character_f1_percent"],
                } if best_f1 else None,
                "f1_gain_over_no_rag": f1_gain,
            },
            "configs": configs,
            "metric_note": (
                "自建归一化 EM 与字符 F1 口径（course/evaluate.py），非 CMRC 官方隐藏测试榜单。"
            ),
        }

    def progress(self):
        """Count unique completed IDs even before a run writes its summary."""
        result = []
        for root in self.search_dirs:
            if not root.is_dir():
                continue
            for manifest in sorted(root.glob("*/run.json")):
                if manifest.parent.name.startswith("."):
                    continue
                meta = _read_json(manifest)
                total = meta.get("count") or meta.get("limit")
                if not total:
                    total = 50 if meta.get("test_set") == "smoke" else 3219
                for config in sorted(manifest.parent.glob("*/config.json")):
                    path = config.with_name("predictions.jsonl")
                    ids = set()
                    if path.is_file():
                        with path.open("rb") as f:
                            for line in f:
                                if not line.endswith(b"\n"):
                                    continue
                                ids.add(json.loads(line)["question_id"])
                    result.append({"run": manifest.parent.name, "config": config.parent.name,
                                   "done": len(ids), "total": total})
        return result

    def list_runs(self):
        runs = []
        for run_dir, is_sample in self._iter_run_roots():
            runs.append(self._load_run_summary(run_dir, is_sample))
        # Prefer real runs over sample runs
        runs.sort(key=lambda r: (r["is_sample"], -r["total_questions"], r["run_name"]))
        return runs

    def get_cases(
        self,
        run_name,
        config_name,
        status="all",
        query="",
        page=1,
        page_size=20,
    ):
        run_dir, is_sample = self._resolve_run_dir(run_name)
        if run_dir is None:
            raise FileNotFoundError("Unknown experiment run: " + str(run_name))
        if not config_name or "/" in config_name or "\\" in config_name or ".." in config_name:
            raise FileNotFoundError("Invalid config name")
        pred_path = run_dir / config_name / "predictions.jsonl"
        packed = _packed(run_dir)
        if config_name not in packed and not pred_path.is_file():
            raise FileNotFoundError("No predictions.jsonl for config: " + config_name)

        predictions = packed.get(config_name) or _read_jsonl(pred_path)
        gold_candidates = [
            run_dir / "gold.jsonl",
            *self.gold_files,
        ]
        gold_map, _ = _load_gold_index(gold_candidates)

        metrics_path = run_dir / config_name / "metrics.json"
        top_k = 4
        if metrics_path.is_file():
            top_k = int(_read_json(metrics_path).get("top_k", 4))

        needle = (query or "").strip().casefold()
        enriched = []
        stats = {"total": 0, "em": 0, "miss": 0, "no_hit": 0}

        for row in predictions:
            qid = row.get("question_id", "")
            gold = gold_map.get(qid, {})
            question_text = row.get("question") or gold.get("question", "")
            references = gold.get("answers") or row.get("gold_answers") or []
            gold_sources = gold.get("source_ids") or row.get("gold_source_ids") or []
            answer = row.get("answer", "")
            retrieved = row.get("retrieved_source_ids", [])

            is_em = (
                any(normalize(answer) == normalize(ref) for ref in references)
                if references
                else None
            )
            f1 = (
                round(max(character_f1(answer, ref) for ref in references) * 100.0, 1)
                if references
                else None
            )
            if config_name in packed:
                is_em = bool(row["exact_match"])
                f1 = round(row["character_f1"] * 100, 1)
                retrieval_hit = row["retrieval_hit"]
            elif config_name != "no_rag" and gold_sources and "retrieved_source_ids" in row:
                retrieval_hit = bool(set(retrieved[:top_k]) & set(gold_sources))
            else:
                retrieval_hit = None

            stats["total"] += 1
            if is_em is True:
                stats["em"] += 1
            elif is_em is False:
                stats["miss"] += 1
            if retrieval_hit is False:
                stats["no_hit"] += 1

            if status == "em" and is_em is not True:
                continue
            if status == "miss" and is_em is not False:
                continue
            if status == "no_hit" and retrieval_hit is not False:
                continue

            if needle:
                haystack = " ".join([
                    qid,
                    question_text,
                    answer,
                    " ".join(references),
                    " ".join(retrieved),
                ]).casefold()
                if needle not in haystack:
                    continue

            enriched.append({
                "question_id": qid,
                "question": question_text,
                "answer": answer,
                "references": references,
                "gold_source_ids": gold_sources,
                "retrieved_source_ids": retrieved,
                "exact_match": is_em,
                "character_f1_percent": f1,
                "retrieval_hit": retrieval_hit,
                "latency_seconds": row.get("latency_seconds"),
            })

        page = max(1, int(page))
        page_size = min(100, max(1, int(page_size)))
        total_filtered = len(enriched)
        start = (page - 1) * page_size
        items = enriched[start:start + page_size]

        return {
            "run_name": run_name,
            "config_name": config_name,
            "config_label": CONFIG_LABELS.get(config_name, config_name),
            "is_sample": is_sample,
            "stats": stats,
            "filtered_total": total_filtered,
            "page": page,
            "page_size": page_size,
            "total_pages": max(1, math.ceil(total_filtered / page_size)),
            "cases": items,
        }
