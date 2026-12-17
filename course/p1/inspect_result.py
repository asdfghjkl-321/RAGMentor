"""Show a recorded answer, its score and the exact context recovered from CMRC."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.chunking import chunk_document, parse_knowledge_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question_id")
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    args = parser.parse_args()
    data = args.assets_dir / "data" / "cmrc2018"
    with (data / "eval" / "test.jsonl").open(encoding="utf-8") as source:
        for line in source:
            question = json.loads(line)
            if question["question_id"] == args.question_id:
                break
        else:
            parser.error("Unknown question ID")

    result = {"question": question["question"], "reference_answers": question["answers"],
              "schemes": {}}
    with (args.results / "results.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["question_id"] != args.question_id:
                continue
            parts = []
            for chunk_id in row["retrieved_chunk_ids"]:
                source_id, index = chunk_id.rsplit("#", 1)
                path = data / "knowledge" / "full" / (source_id + ".txt")
                document = parse_knowledge_document(path.read_text(encoding="utf-8"))
                chunk = chunk_document(document, chunk_size=400, overlap=80)[int(index)]
                parts.append("[{}] {}".format(source_id, chunk["text"]))
            context = "\n\n".join(parts)
            digest = hashlib.sha256(context.encode("utf-8")).hexdigest()
            if digest != row["context_sha256"]:
                raise ValueError("Context differs from the original run for " + row["config"])
            result["schemes"][row["config"]] = {
                key: row[key] for key in (
                    "raw_answer", "exact_match", "character_f1", "retrieval_hit",
                    "retrieved_chunk_ids", "latency_seconds",
                )
            }
            result["schemes"][row["config"]]["context"] = context
    if len(result["schemes"]) != 4:
        parser.error("Expected four recorded schemes for this question")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
