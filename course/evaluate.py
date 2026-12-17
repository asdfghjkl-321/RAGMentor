import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    quote_marks = "\"'“”‘’《》「」『』"
    text = "".join(char for char in text if not char.isspace() and char not in quote_marks)
    return text.rstrip("。！？!?；;，,.")


def character_f1(prediction, reference):
    prediction = normalize(prediction)
    reference = normalize(reference)
    if not prediction or not reference:
        return float(prediction == reference)
    shared = sum((Counter(prediction) & Counter(reference)).values())
    return 2.0 * shared / (len(prediction) + len(reference))


def load_records(path):
    records = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            question_id = record["question_id"]
            if question_id in records:
                raise ValueError("Duplicate question_id at line " + str(number))
            records[question_id] = record
    return records


def evaluate(gold, predictions, top_k, *, details=None, retrieval_available=None):
    if not gold:
        raise ValueError("The evaluation set is empty")
    unknown = predictions.keys() - gold.keys()
    if unknown:
        raise ValueError("Predictions contain unknown question IDs")
    exact_matches = 0
    f1_total = 0.0
    retrieval_hits = 0
    if retrieval_available is None:
        retrieval_available = any("retrieved_source_ids" in row for row in predictions.values())
    for question_id, target in gold.items():
        references = target["answers"]
        if not references or not all(isinstance(item, str) and item.strip() for item in references):
            raise ValueError("Invalid reference answers for " + question_id)
        prediction = predictions.get(question_id, {})
        answer = prediction.get("answer", "")
        if not isinstance(answer, str):
            raise ValueError("The predicted answer must be a string")
        scored = question_id in predictions
        em = int(any(normalize(answer) == normalize(item) for item in references)) if scored else None
        f1 = max(character_f1(answer, item) for item in references) if scored else None
        exact_matches += em or 0
        f1_total += f1 or 0.0
        sources = prediction.get("retrieved_source_ids", [])
        if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
            raise ValueError("retrieved_source_ids must be a list of strings")
        hit = bool(set(sources[:top_k]) & set(target["source_ids"]))
        retrieval_hits += int(hit)
        if details is not None:
            details.append({
                "question_id": question_id,
                "question": target["question"],
                "reference_answers": references,
                "reference_source_ids": target["source_ids"],
                "status": "scored" if scored else "pending",
                "exact_match": em,
                "character_f1": f1,
                "retrieval_hit": hit if scored and retrieval_available else None,
            })

    count = len(gold)
    return {
        "total_questions": count,
        "prediction_records": len(predictions),
        "missing_predictions": count - len(predictions),
        "scored_questions": len(predictions),
        "exact_match_count": exact_matches,
        "exact_match_percent": 100.0 * exact_matches / count,
        "character_f1_percent": 100.0 * f1_total / count,
        "retrieval_hit_at_k_percent": 100.0 * retrieval_hits / count if retrieval_available else None,
        "top_k": top_k,
        "metric_note": "Project-level normalized EM and character-overlap F1; not the official CMRC scorer or leaderboard.",
        "normalization": "Unicode NFKC, casefold, whitespace/quote removal and terminal sentence punctuation removal; numeric separators and mathematical symbols are preserved",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", default=5, type=int)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    result = evaluate(load_records(args.gold), load_records(args.predictions), args.top_k)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
