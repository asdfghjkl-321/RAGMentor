"""Frozen-set ablation runner: one variable per config, resumable per question.

Outputs per config: config.json, predictions.jsonl, metrics.json under
RAGAssets/experiments/<run-name>/. Re-running skips recorded question_ids.
"""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
import sys
import time
from urllib.error import URLError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, load_records
from rag.pipeline import GENERATION_PROMPT, MODEL, NO_RAG_PROMPT, PipelineConfig, RagPipeline

CONFIGS = {
    "no_rag": None,
    "vector_top4": PipelineConfig(retrieval="vector", top_k=4),
    "bm25_top4": PipelineConfig(retrieval="bm25", top_k=4),
    "hybrid_top4": PipelineConfig(retrieval="hybrid", top_k=4),
    "hybrid_diversify": PipelineConfig(retrieval="hybrid", top_k=4, rewrite_modes=["diversify"]),
    "hybrid_rerank": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True),
    "full_pipeline": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True, rewrite_modes=["diversify"]),
    "hybrid_top1": PipelineConfig(retrieval="hybrid", top_k=1),
    "hybrid_selected": PipelineConfig(retrieval="hybrid", top_k=4, context_score_ratio=0.72),
    "hybrid_top8": PipelineConfig(retrieval="hybrid", top_k=8, candidates=16),
    "hybrid_chunk200": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=200, overlap=40),
    "hybrid_chunk800": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=800, overlap=160),
}


LEGACY_CONFIGS = [name for name in CONFIGS if name != "hybrid_selected"]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = msvcrt.locking
            lock_args = (lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = fcntl.flock
            lock_args = (lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire(*lock_args)
        except OSError as error:
            raise RuntimeError("Another process is using " + str(directory)) from error
        yield


def load_predictions(path, recover=False):
    if not path.exists():
        return {}
    if recover:
        with path.open("r+b") as target:
            data = target.read()
            if data and not data.endswith(b"\n"):
                start = data.rfind(b"\n") + 1
                try:
                    json.loads(data[start:].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    target.truncate(start)
                    print("Discarded interrupted final line in " + str(path), flush=True)
                else:
                    target.write(b"\n")
    return load_records(path)


def score_predictions(name, gold, predictions, details=None):
    metrics = evaluate(gold, predictions, top_k=4, details=details,
                       retrieval_available=name != "no_rag")
    metrics["mean_latency_seconds"] = (
        sum(row["latency_seconds"] for row in predictions.values()) / len(predictions)
        if predictions else None
    )
    metrics["mean_context_chunks"] = (
        sum(len(row["retrieved_chunk_ids"]) for row in predictions.values()) / len(predictions)
        if predictions else None
    )
    return metrics


def score_config(directory, name, gold, predictions, holdout):
    details = []
    metrics = score_predictions(name, gold, predictions, details)
    with (directory / "scores.tmp").open("w", encoding="utf-8") as output:
        for row in details:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "scores.tmp").replace(directory / "scores.jsonl")
    write_json(directory / "metrics.json", metrics)
    print("[{}] scored {}/{} EM {:.1f} F1 {:.1f}".format(
        name, metrics["scored_questions"], len(gold),
        metrics["exact_match_percent"], metrics["character_f1_percent"]), flush=True)
    return metrics, (score_predictions(
        name, holdout, {key: value for key, value in predictions.items() if key in holdout},
    ) if holdout else None)


def run_config(name, config, pipeline_factory, questions, out_dir, holdout, args):
    directory = out_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    signature = config.signature() if config else "no-rag-fixed-prompt"
    config_path = directory / "config.json"
    record = {"name": name, "signature": signature,
              "config": config.__dict__ if config else None}
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise RuntimeError("Config changed for existing run: " + name)
    elif args.score_only:
        raise ValueError("No saved configuration to score: " + name)
    else:
        write_json(config_path, record)
    predictions_path = directory / "predictions.jsonl"
    predictions = load_predictions(predictions_path, recover=not args.score_only)
    if predictions.keys() - questions.keys():
        raise ValueError("Predictions contain unknown question IDs in " + name)
    if not args.score_only:
        remaining = [row for key, row in questions.items() if key not in predictions]
        remaining = remaining[:args.batch_size]
        if remaining:
            pipeline = pipeline_factory(config)
            answer = pipeline.answer_without_rag if config is None else pipeline.answer
            with predictions_path.open("a", encoding="utf-8", newline="\n") as out:
                for question in remaining:
                    question_id = question["question_id"]
                    try:
                        result = answer(question["question"])
                    except (URLError, TimeoutError, ConnectionError) as error:
                        raise RuntimeError(
                            "{} {} failed; run the same command to retry".format(name, question_id)
                        ) from error
                    entry = {"question_id": question_id, **result}
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    out.flush()
                    predictions[question_id] = entry
                    print("[{}] {}/{} {}".format(
                        name, len(predictions), len(questions), question_id), flush=True)
    return score_config(directory, name, questions, predictions, holdout)


def write_comparison(path, summary):
    columns = ("total_questions", "prediction_records", "scored_questions", "missing_predictions",
               "exact_match_count", "exact_match_percent", "character_f1_percent",
               "retrieval_hit_at_k_percent", "mean_context_chunks", "mean_latency_seconds")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("config", *columns))
        writer.writeheader()
        for name, metrics in summary.items():
            writer.writerow({"config": name, **{key: metrics.get(key) for key in columns}})
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--run-name", default="smoke50-ablation-v1")
    parser.add_argument("--knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--test-set", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=LEGACY_CONFIGS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--exclude-ids", type=Path)
    args = parser.parse_args(argv)
    if any(value is not None and value < 1 for value in (args.limit, args.batch_size)):
        parser.error("--limit and --batch-size must be positive")
    if args.run_name in ("", ".", "..") or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a single directory name")
    assets = (args.assets_dir or Path(__file__).resolve().parents[2] / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    gold_path = data / "eval" / ("smoke_test.jsonl" if args.test_set == "smoke" else "test.jsonl")
    questions = dict(list(load_records(gold_path).items())[:args.limit])
    excluded = ({line.strip() for line in args.exclude_ids.read_text(encoding="utf-8-sig").splitlines()
                 if line.strip()} if args.exclude_ids else set())
    if args.exclude_ids and (not excluded or not excluded < questions.keys()):
        parser.error("--exclude-ids must contain a nonempty proper subset of the selected question IDs")
    holdout = {key: value for key, value in questions.items() if key not in excluded} if excluded else {}
    out_dir = assets / "experiments" / args.run_name
    knowledge = data / "knowledge" / args.knowledge
    embedder = assets / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
    reranker = assets / "models" / "reranker" / "bge-reranker-base"
    weights = assets / "models" / "gguf" / "qwen2.5-3b-instruct-q4_k_m.gguf"

    knowledge_files = list(knowledge.glob("*.txt"))
    if not args.score_only and any(name != "no_rag" for name in args.configs) and not knowledge_files:
        parser.error("No knowledge files in " + str(knowledge))
    selection = {"test_set": args.test_set, "limit": args.limit, "knowledge": args.knowledge,
                 "questions_sha256": hashlib.sha256(
                     json.dumps(questions, sort_keys=True).encode("utf-8")).hexdigest()}
    inputs = dict(selection)
    if not args.score_only:
        model_files = [weights, *embedder.rglob("*")]
        if any(CONFIGS[name] and CONFIGS[name].rerank for name in args.configs):
            if not reranker.is_dir():
                parser.error("Missing reranker files in " + str(reranker))
        model_files.extend(reranker.rglob("*"))
        inputs.update(
            knowledge_sha256=fingerprint(knowledge_files),
            models_sha256=fingerprint(p for p in model_files if p.is_file()
                                      and not p.name.endswith((".part", ".segment"))),
            model=MODEL, generation_prompt=GENERATION_PROMPT, no_rag_prompt=NO_RAG_PROMPT,
            pipeline_sha256=fingerprint(Path(__file__).with_name("rag").glob("*.py")),
        )
    pipeline_cache = {}

    def factory(config):
        if config is None:
            pipeline = RagPipeline.__new__(RagPipeline)
            pipeline.config = PipelineConfig()
            return pipeline
        key = (config.chunk_size, config.overlap, config.rerank)
        if key not in pipeline_cache:
            embedding = out_dir / "embeddings-{}-{}.npy".format(*key[:2])
            print("Preparing {} chunks for {} (cache {}).".format(
                config.chunk_size, args.knowledge, "found" if embedding.exists() else "new"), flush=True)
            pipeline_cache[key] = RagPipeline(knowledge, embedder, reranker if config.rerank else None,
                                              config, embedding_cache=embedding)
        pipeline = pipeline_cache[key]
        pipeline.config = config
        return pipeline

    started = time.time()
    with run_lock(out_dir):
        manifest_path = out_dir / "run.json"
        if manifest_path.is_file():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            if any(previous.get(key) != value for key, value in inputs.items()):
                parser.error("Run inputs changed; choose a new --run-name")
        elif args.score_only or any(out_dir.glob("*/predictions.jsonl")):
            parser.error("A matching run.json is required; for a new run choose a new --run-name")
        else:
            write_json(manifest_path, inputs)
        summary = {}
        holdout_summary = {}
        for name in dict.fromkeys(args.configs):
            metrics, holdout_metrics = run_config(
                name, CONFIGS[name], factory, questions, out_dir, holdout, args
            )
            summary[name] = metrics
            if holdout_metrics is not None:
                holdout_summary[name] = holdout_metrics
        write_json(out_dir / "summary.json", summary)
        write_comparison(out_dir / "comparison.csv", summary)
        if holdout_summary:
            write_json(out_dir / "holdout.json", {"excluded_question_ids": sorted(excluded)})
            write_comparison(out_dir / "comparison_holdout.csv", holdout_summary)
    print("Total minutes:", round((time.time() - started) / 60, 1))


if __name__ == "__main__":
    main()
