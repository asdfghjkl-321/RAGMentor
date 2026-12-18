"""Paired Base/LoRA comparison on P1 retrieval, never on training examples."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import evaluate, load_records
from p1.replay import ASSETS, records, digest


def prepare(assets, strategy):
    gold, smoke, _, groups = records(assets, (strategy,))
    training = load_records(assets / "data/cmrc2018/eval/train_sft.jsonl")
    seen = {r["source_id"] for r in training.values()}
    rows = []
    for qid in sorted(smoke):
        q = gold[qid]
        if qid in training or seen.intersection(q["source_ids"]):
            raise ValueError("Question or reference document overlaps training: " + qid)
        r = groups[strategy][qid]
        rows.append({"question_id": qid, "answers": q["answers"], "question": q["question"],
                     "context": r["context"], "context_sha256": r["context_sha256"],
                     "retrieved_chunk_ids": r["retrieved_chunk_ids"],
                     "retrieved_source_ids": r["retrieved_source_ids"], "source_ids": q["source_ids"]})
    if len(rows) != 50:
        raise ValueError("Expected the 50 frozen questions")
    return rows


def compare(rows, base, tuned):
    gold = {r["question_id"]: r for r in rows}
    if set(base) != set(gold) or set(tuned) != set(gold) or len(gold) != len(rows):
        raise ValueError("Expected one answer from each model per question")
    details = {}
    result = {}
    for name, predictions in (("base", base), ("lora", tuned)):
        for qid, row in gold.items():
            if predictions[qid]["context_sha256"] != row["context_sha256"]:
                raise ValueError("Context mismatch for " + qid)
        details[name] = []
        result[name] = evaluate(gold, predictions, 4, details=details[name], retrieval_available=False)
    result["changes_pp"] = {k: result["lora"][k] - result["base"][k]
                            for k in ("exact_match_percent", "character_f1_percent")}
    changes = [b["exact_match"] - a["exact_match"] for a, b in zip(details["base"], details["lora"])]
    result.update(improved=changes.count(1), regressed=changes.count(-1), unchanged=changes.count(0))
    return result


def export_dashboard(out, rows, left, right, result, strategy):
    suffix = "top1" if strategy == "hybrid_top1" else "top4"
    top_k = 1 if strategy == "hybrid_top1" else 4
    by_qid = {r["question_id"]: r for r in rows}
    hits = sum(
        1 for r in rows
        if set(r.get("retrieved_source_ids", [])[:top_k]) & set(r.get("source_ids", []))
    )
    hit_pct = 100.0 * hits / len(rows)
    top_label = "Top1" if top_k == 1 else "Top4"
    (out / "run_meta.json").write_text(
        json.dumps(
            {
                "title": f"P4 微调前后同题对照 · 50 题未见集（{top_label}）",
                "description": (
                    f"CMRC2018 公开开发集 50 题（与训练集题号及参考文章均无交集），"
                    f"复用 P1 固定 {top_label} 检索原文，同一 4-bit NF4 基础模型贪心解码配对对照。"
                ),
                "dataset": "CMRC2018 dev smoke50 (held-out)",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    summary = {}
    for side, preds, cfg_name in (
        ("base", left, f"lora_base_{suffix}"),
        ("lora", right, f"lora_tuned_{suffix}"),
    ):
        metrics = dict(result[side])
        metrics["top_k"] = top_k
        metrics["retrieval_hit_at_k_percent"] = hit_pct
        summary[cfg_name] = metrics
        cfg_dir = out / cfg_name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        lines = []
        for r in rows:
            qid = r["question_id"]
            rec = dict(preds[qid])
            rec.setdefault("question_id", qid)
            rec["retrieved_source_ids"] = by_qid[qid].get("retrieved_source_ids", [])
            lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        (cfg_dir / "predictions.jsonl").write_text("".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def generate(rows, model_dir, adapter, output):
    from rag.pipeline import GENERATION_PROMPT
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    if sys.platform == "win32":
        import transformers.modeling_utils as _mu
        if hasattr(_mu, "caching_allocator_warmup"):
            _mu.caching_allocator_warmup = lambda *a, **kw: None

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
             quantization_config=quant, device_map={"": 0}, torch_dtype=torch.bfloat16)
    prompts = []
    for r in rows:
        text = GENERATION_PROMPT.format(**r)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                               tokenize=False, add_generation_prompt=True)
        prompts.append(tokenizer(prompt, return_tensors="pt", add_special_tokens=False))
    for name in ("base", "lora"):
        if name == "lora":
            model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
        model.eval()
        path = output / ("predictions_" + name + ".jsonl")
        with torch.inference_mode(), path.open("w", encoding="utf-8") as f:
            for r, inputs in zip(rows, prompts):
                ids = inputs.to(model.device)
                seq = model.generate(**ids, do_sample=False, max_new_tokens=64,
                                     pad_token_id=tokenizer.eos_token_id)
                answer = tokenizer.decode(seq[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
                pred = {"question_id": r["question_id"], "answer": answer.strip(),
                        "context_sha256": r["context_sha256"],
                        "prompt_sha256": digest(str(ids.input_ids.tolist()))}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets-dir", type=Path, default=ASSETS)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--strategy", choices=["hybrid_top1", "hybrid_top4"], default="hybrid_top1")
    ap.add_argument("--dashboard", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    assets = args.assets_dir
    out = args.out_dir or assets / "experiments" / ("p4-paired-" + args.strategy)
    base = args.base or assets / "models/Qwen2.5-3B-Instruct"
    adapter = args.adapter or assets / "runtime/saves/ragmentor-qlora-full"
    rows = prepare(assets, args.strategy)
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if inputs.exists() and inputs.read_text("utf-8") != payload:
        ap.error("Inputs changed. Select a new --out-dir.")
    inputs.write_text(payload, encoding="utf-8")
    print("Verified", len(rows), "held-out retrieval contexts:", inputs)
    if args.prepare_only:
        return
    if not args.score_only:
        for path in (base / "config.json", adapter / "adapter_config.json", adapter / "adapter_model.safetensors"):
            if not path.is_file():
                ap.error("Missing local weights or config: " + str(path))
        if any(out.glob("predictions_*.jsonl")):
            ap.error("Existing predictions. Use --score-only or choose a new --out-dir.")
        generate(rows, base, adapter, out)
    left, right = [load_records(out / f"predictions_{name}.jsonl") for name in ("base", "lora")]
    result = compare(rows, left, right)
    if any(not left[q].get("prompt_sha256") or left[q]["prompt_sha256"] != right[q].get("prompt_sha256") for q in left):
        ap.error("Model input tokens differ")
    result.update(strategy=args.strategy, dataset="CMRC2018 dev smoke50", input_sha256=digest(payload))
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.dashboard:
        export_dashboard(out, rows, left, right, result, args.strategy)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
