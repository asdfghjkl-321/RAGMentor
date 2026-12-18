"""Recover P1's recorded contexts without a model or external services."""
import hashlib
import json
from pathlib import Path

from evaluate import load_records
from rag.chunking import chunk_document, parse_knowledge_document

COURSE = Path(__file__).resolve().parents[1]
ASSETS = COURSE.parent.parent / "RAGAssets"
RESULTS = COURSE / "p1/results"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def records(assets, configs, results=RESULTS):
    root = Path(assets) / "data/cmrc2018"
    gold = load_records(root / "eval/test.jsonl")
    smoke = load_records(root / "eval/smoke_test.jsonl")
    excluded = json.loads((results / "holdout.json").read_text("utf-8"))["excluded_question_ids"]
    run = json.loads((results / "run.json").read_text("utf-8"))
    if digest(json.dumps(gold, sort_keys=True)) != run["questions_sha256"]:
        raise ValueError("P1 test set mismatch")
    if set(smoke) != set(excluded) or not smoke.keys() < gold.keys():
        raise ValueError("P1 calibration split mismatch")
    chunks = {}
    for path in sorted((root / "knowledge/full").glob("*.txt")):
        for c in chunk_document(parse_knowledge_document(path.read_text("utf-8"))):
            chunks[c["chunk_id"]] = c["text"]
    groups = {k: {} for k in configs}
    with (results / "results.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            name, qid = r["config"], r["question_id"]
            if name not in groups:
                continue
            if qid in groups[name] or qid not in gold:
                raise ValueError(f"Duplicate or unknown {name}/{qid}")
            ids = r["retrieved_chunk_ids"]
            if len(ids) != {"hybrid_top1": 1, "hybrid_top4": 4}[name]:
                raise ValueError(f"Unexpected chunk count {name}/{qid}")
            r["context"] = "\n\n".join(f"[{i.rsplit('#', 1)[0]}] {chunks[i]}" for i in ids)
            if digest(r["context"]) != r["context_sha256"]:
                raise ValueError(f"Context mismatch {name}/{qid}")
            groups[name][qid] = r
    if any(group.keys() != gold.keys() for group in groups.values()):
        raise ValueError("Missing P1 predictions")
    if len(groups) == 2:
        for qid in gold:
            if groups["hybrid_top1"][qid]["retrieved_chunk_ids"] != groups["hybrid_top4"][qid]["retrieved_chunk_ids"][:1]:
                raise ValueError(f"Incompatible rankings for {qid}")
    return gold, set(smoke), chunks, groups
