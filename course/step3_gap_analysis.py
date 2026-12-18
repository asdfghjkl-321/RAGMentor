"""Calibrate a Top1/Top4 policy on the 50 frozen questions, then replay P1."""
import argparse
import json
import statistics
from pathlib import Path

from evaluate import evaluate, load_records
from p1.replay import ASSETS, COURSE, records
from rag.selector import compute_gap_delta

TOP1, TOP4 = "hybrid_top1", "hybrid_top4"
GRID = (0.0025, 0.005, 0.01, 0.015, 0.0163, 0.02, 0.03, 0.04, 0.06)
DEFAULT_DIR = COURSE / "p3/results"


def calculate_scores(assets, gold, chunks, four):
    """Score the actual first/fourth passages, even when retrieved by BM25 alone."""
    from rag.embedder import E5Embedder
    model = E5Embedder(assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small")
    matrix = model.index(list(chunks.values()), assets / "runtime/e5-cache")
    vectors = dict(zip(chunks, matrix))
    for qid, question in gold.items():
        ids = four[qid]["retrieved_chunk_ids"]
        query = model.embed_query(question["question"])
        yield {"question_id": qid, "first": ids[0], "fourth": ids[3],
               "s1": float(query @ vectors[ids[0]]), "s4": float(query @ vectors[ids[3]])}


def score(group, questions):
    predictions = {q: group[q] for q in questions}
    result = evaluate(questions, predictions, top_k=max(len(r["retrieved_chunk_ids"]) for r in predictions.values()))
    result["mean_chunks"] = statistics.mean(len(r["retrieved_chunk_ids"]) for r in predictions.values())
    return result


def choose(groups, gaps, threshold, ids):
    return {q: groups[TOP1 if gaps[q] >= threshold else TOP4][q] for q in ids}


def calibrate(questions, groups, gaps):
    trials = []
    for threshold in GRID:
        chosen = choose(groups, gaps, threshold, questions)
        result = score(chosen, questions)
        trials.append({"threshold": threshold, "correct": result["exact_match_count"],
                       "f1": result["character_f1_percent"], "mean_chunks": result["mean_chunks"]})
    best = max(trials, key=lambda r: (r["correct"], r["f1"], -r["mean_chunks"]))
    return best["threshold"], trials


def export_dashboard(directory, summary, groups, adaptive, smoke):
    """Export only held-out answers, with no invented live latencies."""
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"title": "P3 分差选段 · 3,169 题", "description":
                "排除校准题，回放 P1 实测回答。无新增模型推理，不比较耗时。"}
    for name, group in {**groups, "hybrid_adaptive": adaptive}.items():
        target = directory / name
        target.mkdir(exist_ok=True)
        path = target / "predictions.jsonl"
        with path.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for qid, row in group.items():
                if qid not in smoke:
                    record = {k: row[k] for k in ("question_id", "answer", "retrieved_source_ids",
                                                   "retrieved_chunk_ids", "context_sha256")}
                    record["selected"] = row["config"]
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        path.with_suffix(".tmp").replace(path)
    for name, payload in (("run_meta", metadata), ("summary", summary)):
        (directory / (name + ".json")).write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")


def replay(gold, smoke, groups, similarities, out, dashboard=None):
    if similarities.keys() != gold.keys() or len(smoke) != 50 or len(gold) != 3219:
        raise ValueError("Expected 50 calibration questions and 3,169 held-out questions")
    gaps = {}
    for q, row in similarities.items():
        ids = groups[TOP4][q]["retrieved_chunk_ids"]
        if (row["first"], row["fourth"]) != (ids[0], ids[3]):
            raise ValueError("Wrong ranking for " + q)
        if not all(-1.001 <= row[k] <= 1.001 for k in ("s1", "s4")):
            raise ValueError("Invalid cosine similarity")
        gaps[q] = compute_gap_delta({"vector_score": row["s1"]}, {"vector_score": row["s4"]})
    calibration = {q: r for q, r in gold.items() if q in smoke}
    threshold, trials = calibrate(calibration, groups, gaps)
    policy = {"method": "P1 answer replay; E5 cosine first minus fourth",
              "chosen_gap_delta": threshold, "grid": trials, "calibration_ids": sorted(smoke)}
    (out / "policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    adaptive = choose(groups, gaps, threshold, gold)
    summary = {}
    for name, questions in (("calibration", calibration),
                            ("holdout", {q: r for q, r in gold.items() if q not in smoke})):
        summary[name] = {k: score(g, questions) for k, g in {**groups, "hybrid_adaptive": adaptive}.items()}
    with (out / "choices.jsonl").open("w", encoding="utf-8") as f:
        for q, r in adaptive.items():
            f.write(json.dumps({"question_id": q, "split": "calibration" if q in smoke else "holdout",
                                "gap": gaps[q], "selected": r["config"],
                                "context_sha256": r["context_sha256"]}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if dashboard:
        export_dashboard(dashboard, summary["holdout"], groups, adaptive, smoke)
    print("threshold", threshold, "holdout EM", summary["holdout"]["hybrid_adaptive"]["exact_match_percent"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--dashboard", action="store_true", help="Write a local dashboard run under RAGAssets")
    parser.add_argument("--scores", type=Path, help="Replay previously computed E5 scores without model files")
    args = parser.parse_args()
    gold, smoke, chunks, groups = records(args.assets_dir, (TOP1, TOP4))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.scores or args.output / "similarities.jsonl"
    if not args.scores:
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as f:
            for r in calculate_scores(args.assets_dir, gold, chunks, groups[TOP4]):
                f.write(json.dumps(r) + "\n")
        temp.replace(path)
    replay(gold, smoke, groups, load_records(path), args.output,
           args.assets_dir / "experiments/p3-holdout" if args.dashboard else None)


if __name__ == "__main__":
    main()
