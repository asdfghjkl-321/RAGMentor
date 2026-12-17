# Step 4 结果：全库 200 题 3 组对照（knowledge/full, 3251 篇）

- 数据：`test.jsonl` 剔除 50 题冒烟题后，按固定种子 20261216 随机抽 200 题（剩余 3169 题，种子 20261216）。
- 知识库：`knowledge/full`（3251 篇，含 2403 篇训练上下文 + 848 篇公开 dev 上下文）
- 配置：`hybrid_top1`（top_k=1）、`hybrid_top4`（top_k=4）、`hybrid_adaptive`（top_k=4 + 锁定 gap_delta=0.0163)；延迟为 200 题逐题统计。

| 配置 | EM% | F1% | Hit@K% | 平均段数 | 延迟 mean(min,max) 秒 |

|---|---|---|---|---|---|

| hybrid_top1 | 0.4 | 0.9 | 0.0 | 1.00 | 0.217 (0.121, 0.790) |
| hybrid_top4 | 0.6 | 3.4 | 0.0 | 3.94 | 0.441 (0.243, 0.923) |
| hybrid_adaptive | 0.6 | 3.1 | 0.0 | 3.50 | 0.324 (0.154, 0.897) |
> 指标口径：项目级归一化 EM、字符级 F1、检索命中率 Hit@K（按各配置 top_k，非官方 CMRC 评分）；平均段数为每题检索选中的上下文段数均值；延迟为逐题耗时统计（mean/min/max，单位秒）。原始逐题数据见 `experiments/step4-full-knowledge-200/<配置>/predictions.jsonl` 与 `metrics.json`、`latency.json`。
