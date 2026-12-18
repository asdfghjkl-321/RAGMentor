# 报告统稿规范（P2）

课程要求：PDF 报告 8–15 页，含 2–3 个错误案例、失败尝试分析、开源与 AI 辅助如实披露。

## 1. 交付状态

第 0 至 12 章已统稿。第 5 章表格由 p3/results 中的结果自动生成。第 7 章列出微调训练集观察与未见题评测准备情况，因缺少适配器权重暂不报告新题收益。第 10 章按要求只给出本机演示方式。

## 2. 构建 PDF

```powershell
python course/report/build_report.py
```

产出 `course/report/report.md`、`course/report/report.html` 与 `course/report/report.pdf`。
构建脚本只用标准库，PDF 打印用本机 Edge 无头模式，不需要额外安装依赖。
只出 HTML 时加 `--no-pdf`。

## 3. 红线

- 课程私有仓 LLMentor 的代码与密钥不得进入本仓库与报告。
- `RAGAssets/runtime/`（密钥、数据库、日志）不入库、不进报告。
- CMRC2018 派生内容保留署名并沿用 CC-BY-SA-4.0。
