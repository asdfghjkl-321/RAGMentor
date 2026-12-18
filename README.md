# RAGMentor — 中文百科 RAG 问答（人工智能基础课程项目）

基于 [AnythingLLM v1.20.0](https://github.com/Mintplex-Labs/anything-llm)（MIT 许可）二次开发的本地化中文百科检索增强问答系统。全部推理在本机完成（RTX 4060 Laptop 8GB 可跑），零云端 API 成本，回答附原文引用。

> 上游平台文档见 [README.upstream.md](README.upstream.md)。本仓库的课程代码全部在 [`course/`](course/) 目录。

## 课程验收入口

在仓库根目录运行。默认资产目录为同级的 `../RAGAssets`。本机演示不会自动创建公网隧道。

```powershell
python course/demo/local.py
# 已准备模型、评测依赖和 llama-server 时，用以下命令代替上一行
../RAGAssets/runtime/venv/Scripts/python.exe -X utf8 course/demo/local.py --live
```

访问 http://127.0.0.1:7860 。[只读演示脚本说明](course/DEPLOY.md)包括实时模式要求和停止方式。

- [P1 全量结果](course/p1/README.md)已接入看板。无需预先拆分 results.jsonl，安装评测包后可按题号查看问题和参考答案。
- [P3 分差策略](course/p3/README.md)在 50 题上选定阈值 0.04，在其余 3,169 题上回放，EM 为 25.21%。与 P1 的 72% 融合分筛选分开报告。
- [P4 同题对照](course/lora/README.md)默认读取未参与微调的 50 题与 P1 实际段落，4-bit NF4 同基座贪心对照下 EM 由 42.00% 升至 76.00%（字符 F1 74.53% → 91.21%，19 改善 / 2 退化；详细分析见 [`paired_comparison.md`](course/lora/results/paired_comparison.md)），并保留训练集历史观察（14% → 38%）。
- [报告源文件](course/report/chapters/)按序合并。Windows 下运行 `python course/report/build_report.py` 用本机 Edge 输出 PDF。

## 架构

```
浏览器 ── AnythingLLM 网页 (127.0.0.1:3001)
              │
              ├─ 文档处理 collector (127.0.0.1:8888)
              ├─ 向量库 LanceDB + SQLite（外置资产目录）
              ├─ 嵌入 multilingual-e5-small (ONNX, CPU)
              └─ 生成 Qwen2.5-3B-Instruct Q4_K_M
                    └─ llama-server Vulkan (127.0.0.1:8080)

course/rag 增强实验管线（独立于网页，用于消融实验）
  切块(可配) → BM25(jieba) + e5向量 → RRF融合 → bge-reranker重排 → Qwen生成
  查询重写：分解 / 富化 / 多样化 / 后退提问
```

## [CMRC2018 数据下载](https://github.com/s1mple-less/RAGMentor/releases/tag/cmrc2018-v1.0)

将所需压缩包直接解压到与 `RAGMentor` 同级的 `RAGAssets` 目录。完整复现请合并解压三个包。

- [微调训练集](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-SFT.zip)（P4）含 9,086 条 Alpaca 样本，解压后位于 `RAGAssets/data/cmrc2018/eval/train_sft.jsonl`。
- [评测集与清单](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-Eval.zip) 含验证集 1,023 题、公开 dev 测试集 3,219 题、抽样 50 题及 `manifest.json`。验证集为问答评测格式。
- [知识库](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-Knowledge.zip) 含 148 篇抽样库与 3,251 篇全库。

数据改编自 [CMRC2018 contributors](https://github.com/ymcui/cmrc2018)，沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。

## 快速开始（Windows / PowerShell）

前置：Node ≥ 18、Python ≥ 3.8、Git；NVIDIA 显卡（Vulkan 可用）。

```powershell
git clone https://github.com/s1mple-less/RAGMentor.git
cd RAGMentor

# 1. 安装依赖（三个子项目）
cd server;    yarn install --frozen-lockfile; cd ..
cd collector; yarn install --frozen-lockfile; cd ..
cd frontend;  yarn install --frozen-lockfile; cd ..

# 2. 下载模型（约 2.6GB，含 SHA256 校验；国内走魔搭/官方镜像）
node course\download_models.mjs
python course\download_reranker.py

# 3. 已解压上述三个数据包可跳到第 4 步。若从原始数据生成，请执行以下三行。
git clone https://github.com/ymcui/cmrc2018.git ..\RAGAssets\sources\cmrc2018
git -C ..\RAGAssets\sources\cmrc2018 checkout --detach c0eb1b6ba219847457e6af3180da722bbeb656af
python course\prepare_cmrc.py --raw-dir ..\RAGAssets\sources\cmrc2018\data --output-dir ..\RAGAssets\data\cmrc2018 --source-commit c0eb1b6ba219847457e6af3180da722bbeb656af

# 4. 生成数据库与前端
$db = [IO.Path]::GetFullPath((Join-Path (Get-Location).Path '../RAGAssets/runtime/storage/anythingllm.db'))
$env:DATABASE_URL = 'file:' + $db.Replace('\','/')
node server\node_modules\prisma\build\index.js generate --schema server\prisma\schema.prisma
node server\node_modules\prisma\build\index.js migrate deploy --schema server\prisma\schema.prisma
cd frontend; $env:VITE_API_BASE="/api"; yarn build; cd ..
Copy-Item frontend\dist\* server\public\ -Recurse -Force

# 5. 一键启动（模型 + 文档服务 + 网页）
python course\start.py
```

打开 `http://127.0.0.1:3001`，建工作区后导入 `RAGAssets\data\cmrc2018\knowledge\smoke\` 下的文档即可问答。批量导入：`python course\import_cmrc.py --workspace <slug>`。

注意：`RAGAssets/`（数据、模型、数据库、密钥、日志）与代码仓分离，**不入库不分发密钥**；`.env` 真实文件由 `course/bootstrap.py` 生成在资产目录。

## 实验复现

```powershell
python -m venv ..\RAGAssets\runtime\venv
..\RAGAssets\runtime\venv\Scripts\python.exe -m pip install -r course/requirements-eval.txt
cd course
..\..\RAGAssets\runtime\venv\Scripts\python.exe -X utf8 run_experiments.py
```

- 冻结 50 题冒烟集 × 11 配置消融（无RAG / 向量 / BM25 / 混合 / +重写 / +重排 / TopK 1·4·8 / 切块 200·400·800）。
- 断点续跑：重复执行跳过已完成题目。
- 评分：`course/evaluate.py`（归一化 EM、字符 F1、Hit@K）。**本项目自建口径，非 CMRC 官方评分器或榜单。**
- 单测：`python -m unittest discover -s course/tests`（含数据管线、RAG 模块与演示服务单测）。

## 在线演示前端与实验看板（P6）

仓库提供独立轻量只读演示站 [`course/demo/`](course/demo/)，直接调用 `course/rag` 混合检索管线与本地 `Qwen2.5-3B`（零额外 Web 框架依赖），集成**百科问答 + 原文引用高亮 + 有无 RAG 双栏对比 + 实验对比看板 + 逐题查看器**，内置只读保护与 IP 限流：

```powershell
# 预览模式（零依赖，直接体验界面与基线看板）
python course\demo\server.py --demo --port 7860

# 实时本地 RAG 模式（需先启动 python course\start.py --component model）
..\RAGAssets\runtime\venv\Scripts\python.exe -X utf8 course\demo\server.py --port 7860 --trust-proxy
```

打开 `http://127.0.0.1:7860` 即可使用。公网暴露（Cloudflare Tunnel / frp）、接入 P1 全量实验产物与保活检查见 [course/DEPLOY.md](course/DEPLOY.md)。

主要发现（50 题冒烟集）：RAG 使字符 F1 从 7.7 → 62+；对 3B 小模型，Top1 上下文（EM 42%）优于 Top4（26%）；重排/重写收益小、延迟翻倍。检索命中率在此集无区分度（知识库含全部证据文档），需全量库验证。

## P1 全量评测（Windows / PowerShell）

本次实跑的对比表、逐题输出和实际上下文的复查方法见 [P1 全量评测结果](course/p1/README.md)。

在项目根目录执行以下命令。需要 Python 3.10、Node.js 18 或更高版本、Git、可用的 Vulkan 驱动和约 3 GB 模型下载空间。命令行评测直接调用本地模型，网页服务、数据库和 Yarn 依赖可以省去。

### 准备资产并启动模型

```powershell
$assets = [IO.Path]::GetFullPath((Join-Path (Get-Location).Path '../RAGAssets'))
python -m venv "$assets\runtime\venv"
$evalPython = Join-Path $assets 'runtime\venv\Scripts\python.exe'
& $evalPython -m pip install -r course\requirements-eval.txt

$cmrcCommit = 'c0eb1b6ba219847457e6af3180da722bbeb656af'
$cmrcSource = Join-Path $assets 'sources\cmrc2018'
New-Item -ItemType Directory -Force (Split-Path $cmrcSource) | Out-Null
git clone https://github.com/ymcui/cmrc2018.git $cmrcSource
git -C $cmrcSource checkout --detach $cmrcCommit
& $evalPython -X utf8 course\prepare_cmrc.py --raw-dir $cmrcSource --output-dir "$assets\data\cmrc2018" --source-commit $cmrcCommit

node course\download_models.mjs $assets
$archive = Join-Path $assets 'llama-b11425-bin-win-vulkan-x64.zip'
$releaseUrl = 'https://github.com/ggml-org/llama.cpp/releases/download/b11425/llama-b11425-bin-win-vulkan-x64.zip'
Invoke-WebRequest -Uri $releaseUrl -OutFile $archive
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne 'a3287ac487ab5d128aefddc507db31c087f2a41c6e03b01f37fbe0bc45e8717d') {
    throw 'llama.cpp 压缩包的 SHA256 与官方发布值不符'
}
Expand-Archive -LiteralPath $archive -DestinationPath "$assets\runtime\llama-server"

& "$assets\runtime\llama-server\llama-server.exe" --list-devices
# 将 Vulkan0 换成上一步列出的独立显卡编号。
& $evalPython -X utf8 course\start.py --assets-dir $assets --component model --device Vulkan0
curl.exe --fail --silent --show-error http://127.0.0.1:8080/health
```

准备数据后应得到 3219 道题和 3251 篇全量知识库文档。模型启动后，等 `/health` 返回 `{"status":"ok"}` 再跑批。若服务未就绪，可查看 `$assets\runtime\logs\model.log`。

### 用同一批 10 题验证并续跑

四组共享题集和生成模型，三种检索方案均使用全量知识库。第一条命令每组最多跑 3 道尚未完成的题，第二条在同一运行目录补齐到每组 10 条。之后可重新执行第二条命令，已完成的题不会再次请求模型。

```powershell
$pilot = @('--assets-dir', $assets, '--run-name', 'p1-smoke10', '--knowledge', 'full', '--test-set', 'smoke', '--limit', '10')
$groups = @('no_rag', 'hybrid_top1', 'hybrid_top4', 'hybrid_selected')
& $evalPython -X utf8 course\run_experiments.py @pilot --batch-size 3 --configs @groups
& $evalPython -X utf8 course\run_experiments.py @pilot --configs @groups
```

上下文精选组沿用团队公开演示中的规则。从和固定 Top4 相同的混合检索候选里取前四段，保留 RRF 分数至少达到首段 72% 的段落。P3 使用另一条分差策略，校准题号和阈值记录在 course/p3/results/policy.json。[规则来源](https://github.com/s1mple-less/RAGMentor/blob/19392d08705787af5115330f54e5f41292b67388/course/demo/qa_engine.py#L135)

如需验证离线重评分，先关闭刚启动的模型服务，再用保存的回答和参考答案重算。

```powershell
& $evalPython -X utf8 course\run_experiments.py @pilot --score-only --configs @groups
```

### 跑全量并复查结果

四组小批全部通过后，使用新的运行名处理 3219 题。保留相同的运行名、题集、模型和选段规则可继续补齐未完成题目。

```powershell
$full = @('--assets-dir', $assets, '--run-name', 'p1-full3219', '--knowledge', 'full', '--test-set', 'full')
& $evalPython -X utf8 course\run_experiments.py @full --configs @groups
```

若上一阶段关闭了模型，请先按前文重新启动并检查健康状态。首次运行需要给全库切块计算向量，续跑会复用同一运行目录中的向量文件。批次上限可用 `--batch-size` 指定。若发生超时，按日志中的方案和题号定位后重新执行同一命令。

产物位于 `$assets\experiments\<运行名>`。各组的 `predictions.jsonl` 保存题号、原始回答、实际输入上下文及有序段落 ID，`scores.jsonl` 保存参考答案和逐题得分。按题号关联两个文件即可复查。`comparison.csv` 和 `summary.json` 汇总应评数、成功生成数、成功评分数、EM 正确数和字符 F1。EM 和 F1 按项目自建规则计算，应评数是分母。全量四组应有 12,876 条唯一的“题号 × 方案”记录。

将 course/p1/results/holdout.json 中的 excluded_question_ids 按每行一个题号保存到文本文件，再执行 `& $evalPython -X utf8 course\run_experiments.py @full --configs @groups --score-only --exclude-ids <题号文件>`。结果写入 `comparison_holdout.csv` 和 `holdout.json`，全量对比表仍涵盖全部题目。

## 数据与模型（许可与来源）

| 资产 | 来源 | 许可 | 用途 |
|---|---|---|---|
| CMRC2018 | github.com/ymcui/cmrc2018（固定 commit c0eb1b6） | CC-BY-SA-4.0 | 知识库/训练/测试；衍生数据保留署名与相同许可 |
| Qwen2.5-3B-Instruct GGUF Q4_K_M | Qwen 官方（HF revision 7dabda4） | Apache-2.0 | 生成；预训练权重直接使用，未微调 |
| multilingual-e5-small | MintplexLabs 镜像（HF revision 4fd851a） | MIT | 嵌入 |
| bge-reranker-base 量化 ONNX | Xenova 转换（HF revision 280bcc2） | MIT | 重排 |
| AnythingLLM v1.20.0 | Mintplex-Labs（commit 160afa0） | MIT | 应用平台 |
| llama.cpp b11425 | ggml-org 官方 release | MIT | 推理运行时 |

所有下载均经发布方 SHA256/SHA512 校验，版本见 `course/download_models.mjs`、`course/download_reranker.py` 与资产目录 manifest。

## 声明

- P5 的双口径评分、拒答实验和课程验收记录见 [P5 交付](course/p5/README.md)。

- 本项目为课程作业，使用 AI 编程助手辅助开发（环境搭建、数据处理与实验代码），全部实验结果为本机真实运行产物，逐题记录可复查。
- 测试集为 CMRC2018 公开 dev 集（本项目冻结口径），非官方隐藏 test。
- 团队分工见 [course/TEAM_TASKS.md](course/TEAM_TASKS.md)。
