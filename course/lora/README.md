# P4 配对评测

旧版 results/comparison.md 记录的是训练集观察。独立对照使用 50 道 CMRC2018 公开开发集题，读取 P1 实际命中或漏检的 Top1 原文。先从项目发布页取得三份课程数据，按仓库根目录 README 放置。

```powershell
python course/lora/lora_eval.py --prepare-only
```

脚本检查题号、参考文档和输入 SHA256。准备结果在 ../RAGAssets/experiments/p4-paired-hybrid_top1/inputs.jsonl。该步骤仅需 Python 标准库。切换到 --strategy hybrid_top4 会使用另一输出目录。

## 已完成评测与结果归档

使用 `ragmentor-qlora-full` 在 50 道独立开发集未见题（`hybrid_top1`）上已完成配对评测：同一 4 位 NF4 基础模型贪心解码下，EM 由 **42.00%**（21/50）提升至 **76.00%**（38/50，+34.00 pp），字符 F1 由 **74.53%** 提升至 **91.21%**（+16.68 pp），19 题改善、2 题退化、29 题不变；同时因训练集缺乏拒答样本，拒答数由 2 降至 0。

结果已保存至 `../RAGAssets/experiments/p4-paired-hybrid_top1/`，轻量非文本产物及逐题分析已归档至 [course/lora/results/paired_hybrid_top1/](results/paired_hybrid_top1/) 与 [course/lora/results/paired_comparison.md](results/paired_comparison.md)。

## 复现与看板导出

使用能运行 CUDA 的 PyTorch 环境，安装与原训练环境兼容的 transformers、accelerate、peft（>=0.18.1）、bitsandbytes、numpy、jieba 和 tokenizers。基础模型需为 HF 格式 Qwen2.5-3B-Instruct。适配器文件夹应包含 adapter_config.json 和 adapter_model.safetensors。两组均用同一 4 位基础模型和固定的贪心解码，先保存基础回答，再加载适配器。

```powershell
python course/lora/lora_eval.py --base ../RAGAssets/models/Qwen2.5-3B-Instruct --adapter ../RAGAssets/runtime/saves/ragmentor-qlora-full --dashboard
python course/lora/lora_eval.py --score-only --dashboard
```

结果保存在相同输出目录的 predictions_base.jsonl、predictions_lora.jsonl 和 comparison.json；添加 `--dashboard` 时会同步写入 `run_meta.json`、`summary.json` 及 `lora_base_*` / `lora_tuned_*` 子目录供实验看板加载。脚本校验题目、检索片段和模型输入，输出两套分数、差值与改善、退化题数。重复实验请用 --out-dir 指定新目录。

## 重建训练输入

python course/lora/prepare_training.py 将数据集配置、训练集与固定种子抽样的 200 条试跑数据写到 ../RAGAssets/data/lora。两个 YAML 文件均从仓库根目录解析相对路径。20 步配置在梯度累积 16 时可能跨越一轮数据。正式训练使用全部 9,086 条，当前流程未重新训练。
