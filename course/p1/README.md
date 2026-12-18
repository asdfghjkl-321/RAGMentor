# P1 全量评测结果

本目录收录同一批 3,219 题在无 RAG、固定 Top1、固定 Top4 和上下文精选四种方案下的实测输出，共 12,876 条。评测设置、结论和复跑步骤见[报告第 6 节](../report/chapters/06_full_eval.md)与[项目 README](../../README.md#p1-全量评测windows--powershell)。

- [全量对比表](results/comparison.csv)和[排除冻结冒烟集的对比表](results/comparison_holdout.csv)分别涵盖 3,219 题和 3,169 题。
- [逐题结果](results/results.jsonl)用 `question_id` 与 `config` 标识记录，包含模型原始回答、得分、耗时、输入段落 ID 和实际上下文 SHA256。
- [运行配置](results/run.json)、[离线复评分记录](results/verification.json)和[验收汇总](results/audit.json)记录了输入指纹、原始结果哈希和核对结果。

按项目 README 生成固定版本 CMRC2018 资产后，在仓库根目录执行以下命令，即可查看同一题的题干、参考答案、四组模型回答和实际输入的上下文。脚本逐组校验还原文本的 SHA256，运行时无需启动模型服务。

```powershell
python -X utf8 course\p1\inspect_result.py DEV_49_QUERY_3 --assets-dir ../RAGAssets
```

逐题结果含模型生成文本及 CMRC2018 来源标识。源数据由 CMRC2018 contributors 提供，使用固定提交 `c0eb1b6ba219847457e6af3180da722bbeb656af`。本目录内 `results/` 的评测数据沿用 CC BY-SA 4.0。题集、参考答案和知识库原文由复现者按固定版本本地生成。[数据来源](https://github.com/ymcui/cmrc2018/tree/c0eb1b6ba219847457e6af3180da722bbeb656af) · [许可](https://creativecommons.org/licenses/by-sa/4.0/)
