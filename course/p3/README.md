# 选段回放与再次生成

[结果](results/summary.json)来自 P1 已保存的回答。校准用 50 题，验证用 3,169 题。每题核验 P1 两个输入的 SHA256、首段一致性和题集版本，以融合后第一段与第四段各自的 E5 余弦相似度之差决定读取哪个回答。原先用 0 填充 BM25 独有段落的做法会夸大分差，现对实际片段计算相似度。

- [策略](results/policy.json)保存校准题号和九个候选阈值。按 EM、字符 F1、较少片段的顺序选优。校准后固定 0.04。
- [逐题相似度](results/similarities.jsonl)只含题号、段落编号与分数。[选择记录](results/choices.jsonl)按题号及 selected 对应到 P1 的 config，记录输入指纹。回放不新增模型输出或推理延迟。
- CMRC2018 来自 Cui 等与 CMRC2018 贡献者，固定提交 c0eb1b6。按问题和段落编号关联检索结果，派生数据沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。

在仓库根目录执行，资产默认在同级 RAGAssets。使用已提供的分数无需加载模型。要更新本地演示，加入 --dashboard，它会写入专用目录 RAGAssets/experiments/p3-holdout。

```powershell
python course/step3_gap_analysis.py --scores course/p3/results/similarities.jsonl --dashboard
```

重新计算 E5 分数时不传 --scores。可使用 --output 指定独立目录，避免改变随仓库交付的结果。重新生成回答另需启动 llama-server。以下命令先每组生成 10 条，再续跑其余题目。不同机器和生成采样可能带来差异。

```powershell
python course/step3_gap_analysis.py --output ../RAGAssets/p3-check
python course/step5_full_3219_run.py --configs hybrid_top1,hybrid_top4,hybrid_adaptive --batch-size 10
python course/step5_full_3219_run.py --configs hybrid_top1,hybrid_top4,hybrid_adaptive
```

再次生成默认读取仓库策略，只跑未参与校准的题目。可用 --policy 切换策略，--gold 指定其他题集，--include-smoke 保留校准题，--output 指定新目录。输入变化后请换目录。早期 200 题表和阈值 0.0163 已撤回，历史文件见 Git 提交 fc84c8e。

复用本机演示脚本的模型时，在每次 step5 命令中加 `--model-port 18080`。默认的 8080 用于独立模型服务。

## 两题实时检查

选用 DEV_0_QUERY_0 与 DEV_49_QUERY_3 两题，分别覆盖选四段和选一段的分支。三种方案每组先生成 1 条，再续跑到 2 条，第三次重复运行后 CSV 的 SHA256 保持一致。六条输入的段落 ID 和上下文 SHA256 都与对应的 P1 记录一致。该检查只用于验证脚本和输入，不计入 3,169 题的回放结果。
