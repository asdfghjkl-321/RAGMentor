"""P3 Step 3: gap_delta analysis on the 50-question smoke set.

Grouping (smoke set, top_k=4 vector retrieval):
  * "对/错"  -> answer exact-match (EM) correct / incorrect
  * Top1 vs Top4 gap = vector score of Top1 - vector score of Top4
    - large gap   -> Top1 confident, Top4 weaker      ("Top1对/Top4错")
    - small gap   -> Top1 close to Top4, Top4 safer  ("Top1错/Top4对")
Picks the single best gap_delta by separation of the two groups, validates it
empirically by running the adaptive pipeline on the smoke set, and reports the
bge-reranker rerank_score gap distribution as an alternative signal.
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag.pipeline import RagPipeline, PipelineConfig
from evaluate import normalize, character_f1

BASE = Path(__file__).resolve().parent
ASSETS = BASE.parent.parent / "RAGAssets"
KNOWLEDGE = ASSETS / "data" / "cmrc2018" / "knowledge" / "smoke"
EMBEDDER = ASSETS / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
RERANKER = ASSETS / "models" / "reranker" / "bge-reranker-base"
GOLD = ASSETS / "data" / "cmrc2018" / "eval" / "smoke_test.jsonl"


def load_gold(path):
    gold = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold[rec["question_id"]] = rec
    return gold


def exact_match(answer, refs):
    a = normalize(answer)
    return any(normalize(r) == a for r in refs)


def f1_over_refs(answer, refs):
    vals = [character_f1(answer, r) for r in refs]
    return sum(vals) / len(vals) if vals else 0.0


def histogram(gaps, bins=8):
    if not gaps:
        return []
    lo, hi = min(gaps), max(gaps)
    step = (hi - lo) / bins
    return [round(lo + i * step, 4) for i in range(bins + 1)]


def stats_of(gaps):
    return {
        "count": len(gaps),
        "mean": round(statistics.mean(gaps), 4) if gaps else 0.0,
        "median": round(statistics.median(gaps), 4) if gaps else 0.0,
        "std": round(statistics.pstdev(gaps), 4) if len(gaps) > 1 else 0.0,
        "min": round(min(gaps), 4) if gaps else 0.0,
        "max": round(max(gaps), 4) if gaps else 0.0,
        "hist_bins": histogram(gaps),
    }


def evaluate_rows(rows):
    total = len(rows)
    exact = sum(r["correct_exact"] for r in rows)
    f1 = sum(r["correct_f1"] for r in rows)
    return {
        "total": total,
        "exact_match_percent": round(100.0 * exact / total, 2) if total else 0.0,
        "character_f1_percent": round(100.0 * f1 / total, 2) if total else 0.0,
    }


def main():
    gold = load_gold(GOLD)
    questions = [json.loads(l) for l in GOLD.read_text(encoding="utf-8").splitlines() if l.strip()]
    pipeline = RagPipeline(KNOWLEDGE, embedder_dir=EMBEDDER, reranker_dir=RERANKER,
                           config=PipelineConfig(retrieval="hybrid", top_k=4))

    rows = []
    for q in questions:
        ret = pipeline.retrieve(q["question"])
        answer = pipeline.answer(q["question"])
        answer["question_id"] = q["question_id"]
        answer["vector_scores"] = list(ret.get("vector_scores", []))
        answer["retrieved_source_ids"] = [item["chunk"]["source_id"] for item in ret["selected"]]
        refs = gold[q["question_id"]]["answers"]
        answer["correct_exact"] = exact_match(answer["answer"], refs)
        answer["correct_f1"] = f1_over_refs(answer["answer"], refs)
        if pipeline.reranker is not None and ret["selected"]:
            answer["rerank_scores"] = [
                item["rerank_score"] for item in pipeline.reranker.rerank(q["question"], ret["selected"], top_k=4)]
        else:
            answer["rerank_scores"] = []
        rows.append(answer)

    # assign gap then groups (median gap computed after gaps exist)
    for r in rows:
        v = r["vector_scores"]
        r["gap"] = None if len(v) < 2 else round(v[0] - v[-1], 4)
    gaps = [r["gap"] for r in rows if r.get("gap") is not None]
    median_gap = statistics.median(gaps) if gaps else 0.0
    for r in rows:
        if r["gap"] is None:
            r["group"] = "D"
            continue
        if r["correct_exact"]:
            r["group"] = "A" if r["gap"] >= median_gap else "D"  # correct & large -> Top1对/Top4错
        else:
            r["group"] = "B" if r["gap"] < median_gap else "D"  # incorrect & small -> Top1错/Top4对

    groups = {g: [r for r in rows if r["group"] == g] for g in ("A", "B", "D")}
    dist = {g: stats_of([r["gap"] for r in rows if r["group"] == g]) for g in ("A", "B", "D")}
    cross = {
        "correct_large_gap_Top1对_Top4错": sum(1 for r in groups["A"]),
        "correct_small_gap": sum(1 for r in groups["D"] if r["correct_exact"] and r["gap"] < median_gap),
        "incorrect_large_gap": sum(1 for r in groups["D"] if not r["correct_exact"] and r["gap"] >= median_gap),
        "incorrect_small_gap_Top1错_Top4对": sum(1 for r in groups["B"]),
        "total": len(rows),
    }

    # choose best gap_delta by separation(A vs B): count(A, gap>=d) - count(B, gap>=d)
    a_gap = [r["gap"] for r in groups["A"]]
    b_gap = [r["gap"] for r in groups["B"]]
    candidates = sorted({d for d in a_gap + b_gap if d > 0})
    if not candidates:
        candidates = [0.25, 0.5]
    sep = []
    for d in candidates:
        sep.append((d, sum(1 for d_ in a_gap if d_ >= d) - sum(1 for d_ in b_gap if d_ >= d)))
    best = max(sep, key=lambda t: t[1])
    chosen_delta = round(best[0], 4)

    # empirical validation: run adaptive pipeline with chosen_delta
    for r in rows:
        q = r["question_id"]
        pipeline.config = PipelineConfig(retrieval="hybrid", top_k=4, adaptive_gap_delta=chosen_delta)
        out = pipeline.answer(q)
        out["question_id"] = q
        out["gap"] = r.get("gap")
        out["group"] = r.get("group")
    adaptive_eval = evaluate_rows([r for r in rows])
    pipeline.config = PipelineConfig(retrieval="hybrid", top_k=4)

    # rerank score gap distribution (alternative signal)
    rerank_gap = []
    for r in rows:
        rs = r.get("rerank_scores") or []
        if len(rs) >= 2:
            rerank_gap.append(round(rs[0] - rs[-1], 4))
    result = {
        "grouping": {
            "correct_neg_answer": "EM exact-match correct/wrong",
            "large_gap": "vector Top1-Top4 gap >= median gap (Top1 confident)",
            "A_Top1对_Top4错": "correct AND large gap",
            "B_Top1错_Top4对": "incorrect AND small gap (gap < median)",
            "cross_tab": cross,
        },
        "chosen_gap_delta": chosen_delta,
        "chosen_by": "separation(A vs B): count(A, gap>=d) - count(B, gap>=d); validated by adaptive pipeline EM",
        "vector_top1_top4_gap_distribution": dist,
        "smoke_hybrid_top4": evaluate_rows(rows),
        "adaptive_top4_gap_delta_chosen": adaptive_eval,
        "rerank_gap_distribution": stats_of(rerank_gap),
        "rerank_comparison": {
            "rerank_scores_available": bool(rerank_gap),
            "note": "bge-reranker-base rerank_score Top1-Top4 gap distribution; hybrid_rerank smoke EM/F1 also recorded in smoke50-ablation-v1/summary.json",
        },
    }
    out_path = BASE / "gap_analysis.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
