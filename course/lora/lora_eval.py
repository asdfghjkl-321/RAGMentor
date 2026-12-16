"""P4 微调效果对照实验。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

COURSE = Path(__file__).resolve().parents[1]          # course/
sys.path.insert(0, str(COURSE))
from evaluate import normalize, character_f1          # 项目自建评分口径

BASE = "E:/下载/RAGMentor-main/RAGAssets/models/Qwen2.5-3B-Instruct"
ADAPTER = "E:/下载/RAGMentor-main/RAGAssets/runtime/saves/ragmentor-qlora-full"
KNOWLEDGE = "E:/下载/RAGMentor-main/RAGAssets/data/cmrc2018/knowledge/full"
SYS = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
INSTRUCTION = "请根据提供的原文回答问题，仅输出原文支持的答案。"


def load_rows(gold_path, limit, seed):
    """支持两种输入：
    1) train_sft.jsonl（instruction/input/output）→ input 自带原文
    2) smoke/validation.jsonl（question/answers/source_ids）→ 按需从知识库取原文
    """
    rows = [json.loads(x) for x in gold_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if seed is not None and limit < len(rows):
        import random
        random.Random(seed).shuffle(rows)
    rows = rows[:limit]

    normalized = []
    for r in rows:
        if "input" in r and "output" in r:  # train_sft 格式
            normalized.append({
                "question_id": r.get("question_id", ""),
                "question": r["input"],       # 已含"原文：…问题：…"
                "answers": [r["output"]],
                "source_ids": [r.get("source_id", "")],
            })
        else:                                # eval 格式：拼原文
            context = ""
            for sid in r.get("source_ids", []):
                p = Path(KNOWLEDGE) / (sid + ".txt")
                if p.is_file():
                    context += p.read_text(encoding="utf-8") + "\n"
            q = r["question"]
            normalized.append({
                "question_id": r["question_id"],
                "question": "原文：\n{}\n\n问题：\n{}".format(context.strip(), q) if context else q,
                "answers": r["answers"],
                "source_ids": r.get("source_ids", []),
            })
    return normalized


def build_prompt(question_text):
    """与训练完全一致的 Qwen chat 模板：system + user(instruction + input)。"""
    user = INSTRUCTION + "\n" + question_text
    return (f"<|im_start|>system\n{SYS}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n")


@torch.no_grad()
def generate_all(model, tok, rows, max_new_tokens=64, cutoff_len=512):
    answers = []
    for r in rows:
        prompt = build_prompt(r["question"])
        ids = tok(prompt, return_tensors="pt", truncation=True,
                  max_length=cutoff_len).input_ids.to(model.device)
        out = model.generate(
            input_ids=ids, do_sample=False, max_new_tokens=max_new_tokens,
            pad_token_id=tok.eos_token_id,
        )
        text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        answers.append(text)
    return answers


def score(rows, preds):
    em = sum(any(normalize(p) == normalize(a) for a in r["answers"])
             for r, p in zip(rows, preds))
    f1 = sum(max(character_f1(p, a) for a in r["answers"])
             for r, p in zip(rows, preds))
    n = len(rows)
    return {
        "exact_match_percent": round(100.0 * em / n, 2),
        "character_f1_percent": round(100.0 * f1 / n, 2),
        "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(Path(__file__).parent / "train_sft.jsonl"))
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(Path(args.gold), args.limit, args.seed)
    print(f"[data] {len(rows)} questions from {args.gold}", flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        BASE, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16,
    )
    model.eval()
    print(f"[model] base loaded in {time.time()-t0:.1f}s on {model.device}", flush=True)

    # 1) 微调前
    base_preds = generate_all(model, tok, rows, args.max_new_tokens)
    print("[gen] base done", flush=True)

    # 2) 注入 LoRA adapter，微调后（同一个 base，唯一变量是权重）
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    lora_preds = generate_all(model, tok, rows, args.max_new_tokens)
    print("[gen] lora done", flush=True)

    m_base, m_lora = score(rows, base_preds), score(rows, lora_preds)

    with (out_dir / "predictions_base.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(rows, base_preds):
            f.write(json.dumps({"question_id": r["question_id"], "answer": p}, ensure_ascii=False) + "\n")
    with (out_dir / "predictions_lora.jsonl").open("w", encoding="utf-8") as f:
        for r, p in zip(rows, lora_preds):
            f.write(json.dumps({"question_id": r["question_id"], "answer": p}, ensure_ascii=False) + "\n")

    per_question = [
        {
            "question_id": r["question_id"],
            "reference": r["answers"][0],
            "base": b, "lora": l,
            "base_em": any(normalize(b) == normalize(a) for a in r["answers"]),
            "lora_em": any(normalize(l) == normalize(a) for a in r["answers"]),
        }
        for r, b, l in zip(rows, base_preds, lora_preds)
    ]
    result = {
        "setting": "same questions, same source text (context), only weights differ",
        "gold_file": args.gold,
        "note": "train_sft subset: LoRA saw these during training, scores are optimistic; "
                "use validation/smoke set for a rigorous comparison.",
        "base": m_base, "lora": m_lora,
        "delta_em": round(m_lora["exact_match_percent"] - m_base["exact_match_percent"], 2),
        "delta_f1": round(m_lora["character_f1_percent"] - m_base["character_f1_percent"], 2),
        "metric_note": "Project-level normalized EM and character F1; not official CMRC scorer.",
        "per_question": per_question,
    }
    (out_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# P4 微调前后效果对照",
        "",
        f"- 设置：同一批 {len(rows)} 题、相同原文材料，唯一变量为模型权重（Base vs Base+LoRA）",
        f"- 题集：`{Path(args.gold).name}`" + ("（训练集子集，LoRA 见过，分数偏乐观）" if "train_sft" in args.gold else ""),
        f"- 评分：项目自建归一化 EM / 字符 F1（非 CMRC 官方口径）",
        "",
        "| 模型 | EM (%) | 字符 F1 (%) |",
        "|---|---:|---:|",
        f"| 微调前 Base | {m_base['exact_match_percent']} | {m_base['character_f1_percent']} |",
        f"| 微调后 +LoRA | {m_lora['exact_match_percent']} | {m_lora['character_f1_percent']} |",
        f"| 变化 | {result['delta_em']:+} | {result['delta_f1']:+} |",
        "",
        "## 逐题示例（前 10 题）",
        "",
        "| # | 参考答案 | 微调前 | 微调后 |",
        "|---|---|---|---|",
    ]
    for i, p in enumerate(per_question[:10], 1):
        lines.append(f"| {i} | {p['reference']} | {p['base']} | {p['lora']} |")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines[:12]), flush=True)
    print(f"\n[saved] {out_dir}/comparison.json, comparison.md, predictions_*.jsonl", flush=True)


if __name__ == "__main__":
    main()
