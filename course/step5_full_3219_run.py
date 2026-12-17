"""P3 Step 5: full 3219-question run for the locked pipeline parameters.

Prepared for P1 to execute the locked P3 parameters on the full project test set
(`eval/test.jsonl`, 3219 questions) on the full knowledge base (`knowledge/full`,
3251 documents).

- Locked config (no parameter changes after Step 3): hybrid retrieval + top_k=4
  + adaptive_gap_delta=0.0163.
- Per-question predictions are appended to a checkpoint file, so P1 can resume a
  long run without re-running finished questions.
- Emits per-config metrics.json / latency.json + a summary table (EM%, F1%,
  Hit@K%, average segments, latency mean/min/max) for the team report.

Usage (example, all defaults are the locked P3 parameters):
  python step5_full_3219_run.py
  python step5_full_3219_run.py --configs hybrid_adaptive,hybrid_top4 --batch-size 200 --output RAGAssets/experiments/step5-full-3219
"""
import argparse
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from evaluate import evaluate, load_records
from rag.pipeline import PipelineConfig, RagPipeline

# Locked Step-3 parameters (do not change).
LOCKED_GAP_DELTA = 0.0163
LOCKED_RETRIEVAL = "hybrid"
LOCKED_TOP_K = 4

ASSETS = BASE.parent.parent / "RAGAssets"
DATA = ASSETS / "data" / "cmrc2018"
KNOWLEDGE_FULL = DATA / "knowledge" / "full"
EMBEDDER_DIR = ASSETS / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
GOLD_PATH = DATA / "eval" / "test.jsonl"


def _fallback_parse_knowledge_document(text):
    # Mirror the full-index fallback used by the Step-4 run: two full docs carry
    # an empty title; keep them indexed with a fallback title.
    lines = text.split("\n")
    title = None
    source_id = None
    body_start = 0
    for index, line in enumerate(lines):
        if line.startswith("标题："):
            title = line[len("标题："):].strip()
        elif line.startswith("来源ID："):
            source_id = line[len("来源ID：")].strip()
        elif title and source_id:
            body_start = index + 1
            break
    if not title or not source_id:
        title = source_id or "（无标题）"
    body = "\n".join(lines[body_start:]).strip()
    return {"title": title, "source_id": source_id, "body": body}


def build_pipeline(knowledge_dir, embedder_dir, reranker_dir=None, config=None):
    import rag.pipeline as pipeline_mod

    if pipeline_mod.parse_knowledge_document is not _fallback_parse_knowledge_document:
        pipeline_mod.parse_knowledge_document = _fallback_parse_knowledge_document
    return RagPipeline(knowledge_dir, embedder_dir=embedder_dir,
                       reranker_dir=reranker_dir, config=config)


def make_configs(names):
    configs = {}
    for name in names:
        if name == "hybrid_adaptive":
            configs[name] = PipelineConfig(retrieval=LOCKED_RETRIEVAL, top_k=LOCKED_TOP_K,
                                            adaptive_gap_delta=LOCKED_GAP_DELTA)
        elif name == "hybrid_top4":
            configs[name] = PipelineConfig(retrieval=LOCKED_RETRIEVAL, top_k=LOCKED_TOP_K)
        elif name == "hybrid_top1":
            configs[name] = PipelineConfig(retrieval=LOCKED_RETRIEVAL, top_k=1)
        else:
            raise ValueError("Unknown config: " + name)
    return configs


def _load_gold(path):
    records = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records[json.loads(line)["question_id"]] = json.loads(line)
    return records


def _latency_stats(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def _write_metrics(metrics, latency, config_name, out_dir):
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "latency.json").write_text(
        json.dumps(latency, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_config(config_name, config, pipeline, questions, out_dir, force=False, batch_size=100):
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps({
        "name": config_name,
        "config": config.__dict__,
        "locked_gap_delta": config.adaptive_gap_delta,
        "locked_top_k": config.top_k,
        "locked_retrieval": config.retrieval,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    predictions_path = out_dir / "predictions.jsonl"
    if predictions_path.exists() and not force:
        done = {json.loads(line)["question_id"]
                for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    else:
        done = set()

    segment_counts = []
    batch_index = 0
    with predictions_path.open("a", encoding="utf-8") as out:
        for q in questions:
            if q["question_id"] in done:
                continue
            pipeline.config = config
            started = time.perf_counter()
            result = pipeline.answer(q["question"])
            latency = time.perf_counter() - started
            result["question_id"] = q["question_id"]
            segment_counts.append(len(result.get("retrieved_chunk_ids", [])))
            batch_index += 1
            if batch_index % batch_size == 0:
                out.flush()
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            print("[{}] {}/{} {} (seg={}, latency={:.3f}s)".format(
                config_name, batch_index, len(questions), q["question_id"],
                len(result.get("retrieved_chunk_ids", [])), latency), flush=True)

    metrics = evaluate(load_records(GOLD_PATH), load_records(predictions_path), top_k=config.top_k)
    metrics["config"] = config_name
    metrics["avg_segments"] = round(sum(segment_counts) / len(segment_counts), 3)
    latency_values = [json.loads(line).get("latency_seconds", 0.0)
                      for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    latency = {
        "total_questions": len(questions),
        "predictions_records": len(segment_counts),
        "mean_seconds": round(sum(latency_values) / len(latency_values), 4) if latency_values else 0.0,
        "min_seconds": round(min(latency_values), 4) if latency_values else 0.0,
        "max_seconds": round(max(latency_values), 4) if latency_values else 0.0,
    }
    _write_metrics(metrics, latency, config_name, out_dir)
    return metrics, latency


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default="hybrid_adaptive",
                        help="comma-separated locked configs (default: hybrid_adaptive)")
    parser.add_argument("--gold", default=str(GOLD_PATH))
    parser.add_argument("--output", default=str(ASSETS / "experiments" / "step5-full-3219"))
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="ignore existing predictions checkpoint")
    args = parser.parse_args()

    gold = _load_gold(args.gold)
    questions = [rec for _, rec in gold.items()]
    out_root = Path(args.output)
    config_names = [name.strip() for name in args.configs.split(",") if name.strip()]
    configs = make_configs(config_names)

    print("full test set questions: {}".format(len(gold)))
    print("knowledge/full documents: {}".format(len(list(KNOWLEDGE_FULL.glob("*.txt")))))
    print("configs: {}".format(config_names))

    pipeline = build_pipeline(KNOWLEDGE_FULL, embedder_dir=EMBEDDER_DIR,
                              reranker_dir=ASSETS / "models" / "reranker" / "bge-reranker-base",
                              config=PipelineConfig(retrieval=LOCKED_RETRIEVAL, top_k=LOCKED_TOP_K))
    print("pipeline built (full knowledge): chunks={}".format(len(pipeline.vector.chunks)))

    started = time.time()
    rows = []
    for name in config_names:
        config = configs[name]
        metrics, latency = run_config(name, config, pipeline, questions, out_root / name,
                                       force=args.force, batch_size=args.batch_size)
        rows.append({
            "config": name,
            "em_percent": metrics["exact_match_percent"],
            "f1_percent": metrics["character_f1_percent"],
            "hit_percent": metrics["retrieval_hit_at_k_percent"],
            "avg_segments": metrics["avg_segments"],
            "latency_mean": latency["mean_seconds"],
            "latency_min": latency["min_seconds"],
            "latency_max": latency["max_seconds"],
        })
        print("[{}] EM {:.1f} F1 {:.1f} Hit@K {:.1f} avg_seg {:.2f} latency {:.3f}({:.3f},{:.3f})".format(
            name, metrics["exact_match_percent"], metrics["character_f1_percent"],
            metrics["retrieval_hit_at_k_percent"], metrics["avg_segments"],
            latency["mean_seconds"], latency["min_seconds"], latency["max_seconds"]), flush=True)
    print("total minutes:", round((time.time() - started) / 60, 1))

    summary = {
        "step": "P3 Step 5",
        "purpose": "Locked P3 parameters (hybrid retrieval, top_k=4, adaptive_gap_delta=0.0163) on the full 3219-question project test set with the full knowledge base (knowledge/full, 3251 docs). Executed by P1 with this script for reproducibility; resume via predictions.jsonl checkpoint.",
        "locked_parameters": {
            "retrieval": LOCKED_RETRIEVAL,
            "top_k": LOCKED_TOP_K,
            "adaptive_gap_delta": LOCKED_GAP_DELTA,
        },
        "selection": {
            "source": "RAGAssets/data/cmrc2018/eval/test.jsonl (3219 project test questions)",
            "smoke_removed": 0,
            "questions": [rec["question_id"] for rec in questions],
        },
        "knowledge": {"dir": "knowledge/full", "documents": len(list(KNOWLEDGE_FULL.glob("*.txt")))},
        "comparison_table": rows,
        "outputs": "experiments/step5-full-3219/<config>/{config.json,predictions.jsonl,metrics.json,latency.json}",
    }
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = "# Step 5 全量 3219 题跑批结果（锁定参数，供 P1 执行 / 汇总）\n\n"
    md += "- 数据：`eval/test.jsonl` 全量 {} 题（项目测试集，非官方 CMRC 榜单测试）\n".format(len(gold))
    md += "- 知识库：`knowledge/full`（{} 篇）\n".format(len(list(KNOWLEDGE_FULL.glob("*.txt"))))
    md += "- 锁定参数：retrieval=hybrid、top_k=4、adaptive_gap_delta={}\n".format(LOCKED_GAP_DELTA)
    md += "- 配置：`hybrid_adaptive`（默认，即 Step 3 锁定的唯一配置）；可 --configs 追加对比配置\n\n"
    md += "| 配置 | EM% | F1% | Hit@K% | 平均段数 | 延迟 mean(min,max) 秒 |\n"
    md += "|---|---|---|---|---|---|\n"
    for row in rows:
        md += "| {} | {:.1f} | {:.1f} | {:.1f} | {:.2f} | {:.3f} ({:.3f}, {:.3f}) |\n".format(
            row["config"], row["em_percent"], row["f1_percent"], row["hit_percent"],
            row["avg_segments"], row["latency_mean"], row["latency_min"], row["latency_max"])
    md += "\n> 指标口径：项目级归一化 EM、字符级 F1、检索命中率 Hit@K（按 top_k，非官方 CMRC 评分）；平均段数为每题检索选中的上下文段数均值；延迟为逐题耗时统计（mean/min/max，单位秒）。逐题原始数据见 `experiments/step5-full-3219/<配置>/predictions.jsonl` 与 `metrics.json`、`latency.json`。\n"
    (out_root / "results.md").write_text(md, encoding="utf-8")
    print("summary + results.md written to experiments/step5-full-3219/")


if __name__ == "__main__":
    main()
