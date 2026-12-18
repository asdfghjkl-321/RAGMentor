# RAGMentor 演示站与实验看板部署说明（P6）

## 本机交付方式

Windows 可双击 `course/demo/start-local.cmd` 启动。看到地址后打开 http://127.0.0.1:7860 。结束时双击 `course/demo/stop-local.cmd`。两个脚本只操作本机项目服务。

从仓库根目录运行。预览命令为 `python course/demo/local.py`，无第三方依赖。实时模式按根目录 README 准备 E5、量化 Qwen、Windows Vulkan 版 llama-server 和数据包后运行以下命令。

```powershell
$py = '../RAGAssets/runtime/venv/Scripts/python.exe'
& $py -X utf8 course/step3_gap_analysis.py --scores course/p3/results/similarities.jsonl --dashboard
& $py -X utf8 course/demo/local.py --live
```

访问 http://127.0.0.1:7860 ，按 Ctrl+C 停止，也可在仓库根目录运行 `python course/demo/local.py --stop` 结束同一端口的本机服务。实时脚本会启动专用模型进程，默认 18080 端口，退出时只结束它启动的模型。模型和演示均监听 127.0.0.1。首页问答状态和 /api/health 的 engine.mode 应显示实时模式。若模型未就绪，脚本会明确报错。首次建立向量索引需要几分钟，后续按模型与段落指纹读取缓存。

看板自动加载仓库内 P1 归档，P3 批次通过上述 --dashboard 命令生成。点击跑批进度可刷新外置目录中各配置已写完的题数。下文的公网方案仅作为备选说明，当前交付未启用。

---

## 1. 功能概览

演示站位于 [`course/demo/`](demo/)，纯 Python 标准库提供 HTTP 服务（零额外 Web 框架依赖），包含两大页面：

1. **在线问答演示**：
   - 直接调用课程管线 [`course/rag/pipeline.py`](rag/pipeline.py)（BM25 + `multilingual-e5-small` + RRF 融合 + 可选重排）与本地 `Qwen2.5-3B`（`llama-server`）。
   - 支持策略切换（混合 Top-1 / 上下文精选 / 混合 Top-4 / 无 RAG）、**SSE 流式输出**、**有无 RAG 双栏对比**，以及**原文引用与证据高亮对齐**。
2. **实验对比看板**：
   - 自动扫描 `RAGAssets/experiments/` 与 `course/demo/results/` 下的实验产物（兼容 P1 全量 3219 题与 P3 11 组消融）。
   - 自动渲染核心指标对比柱状图（EM / 字符 F1 / Hit@K）、精度-延迟权衡散点图、可排序对比表（支持一键复制 Markdown 表格 / 导出 CSV），以及**逐题结果查看器（Case Inspector）**。

---

## 2. 本地启动方式

### 方式 A：零依赖预览模式（开发界面 / 无 GPU 机器）

无需下载模型或安装第三方包，即可预览完整前端、内置百科样例检索与看板：

```powershell
python course\demo\server.py --demo --host 127.0.0.1 --port 7860
```

浏览器打开：`http://127.0.0.1:7860`

### 方式 B：完整本地实时 RAG 模式（答辩 / 公开演示用）

1. 先按根目录 [`README.md`](../README.md) 准备好 `RAGAssets/`（模型 + CMRC2018 知识库 + Python venv 依赖 `onnxruntime transformers jieba numpy`）。
2. 启动本地 `llama-server`（8080 端口，只需要启动 `model` 组件，无需启动沉重的 AnythingLLM 后台）：

```powershell
python course\start.py --component model
```

3. 使用项目虚拟环境启动演示站（自动检测 `..\RAGAssets` 中的知识库、嵌入模型与重排模型）：

```powershell
..\RAGAssets\runtime\venv\Scripts\python.exe -X utf8 course\demo\server.py `
  --host 127.0.0.1 `
  --port 7860 `
  --rate-limit 15 `
  --rate-window 60 `
  --max-concurrent 1 `
  --trust-proxy
```

常用参数说明：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `7860` | 监听地址与端口（搭配内网穿透建议保持 `127.0.0.1`） |
| `--assets-dir` | `../RAGAssets` | 外置资产目录路径 |
| `--experiments-dir` | 无 | 额外指定的实验产物目录（优先扫描） |
| `--llm-url` | `http://127.0.0.1:8080/v1/chat/completions` | 本地 `llama-server` 推理地址 |
| `--rate-limit` / `--rate-window` | `20` / `60` | 单 IP 滑动窗口限流（次 / 秒） |
| `--max-concurrent` | `2` | 最大并发推理数（本地 `llama-server --parallel 1` 建议设为 `1` 或 `2`） |
| `--trust-proxy` | 关闭 | 经过 Cloudflare Tunnel / Nginx 反代时开启，以准确识别访客真实 IP |

---

## 3. 接入 P1 / P3 真实实验结果

将 P1 跑完的实验目录（由 `course/run_experiments.py` 或 P1 批量脚本生成）放到以下任一位置：

- `..\RAGAssets\experiments\<run-name>\`（外置目录，不入 Git 仓库）
- 或 `course\demo\results\<run-name>\`（如果团队同意将汇总指标入库，注意不要提交过大文件或密钥）

目录结构示例：

```text
<run-name>/
├── run_meta.json              # 可选：自定义中文标题、说明、数据集名
├── summary.json               # 各配置汇总指标（EM、F1、Hit@K 等）
├── gold.jsonl                 # 可选：标准答案集（若未提供则自动读 RAGAssets/.../eval/test.jsonl）
├── no_rag/
│   ├── metrics.json
│   └── predictions.jsonl      # 提供后自动开启延迟统计与逐题查看器
├── hybrid_top1/
│   ├── metrics.json
│   └── predictions.jsonl
├── hybrid_top4/
│   └── ...
└── adaptive_context/
    └── ...
```

放入后刷新「实验对比看板」页面即可自动识别，真实实验产物会排在内置演示样例之前，并标注绿色「真实实验产物」徽章。

---

## 4. 公开部署方案（给老师直接打开的地址）

> 提醒：按 [`TEAM_TASKS.md`](TEAM_TASKS.md) 约定，公开部署前请先与全组确认所选域名与保活安排。

### 推荐方案：Cloudflare Tunnel（免费 HTTPS，无需公网 IP，直接复用本地 GPU）

1. 安装 `cloudflared`（Windows）：
   ```powershell
   winget install --id Cloudflare.cloudflared
   ```
2. 保持本地 `llama-server`（8080）和 `course/demo/server.py`（7860，开启 `--trust-proxy`）运行。
3. **快速临时公网地址**（几秒生成 `https://xxxx.trycloudflare.com`，适合调试和短期演示）：
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:7860
   ```
4. **固定域名持久化隧道**（适合提交到报告里、答辩与批改期间长期保活）：
   - 在 Cloudflare Zero Trust 控制台创建 Named Tunnel，绑定自己的二级域名（如 `ragmentor.yourdomain.com`）指向 `http://127.0.0.1:7860`，用 `cloudflared tunnel run <tunnel-name>` 常驻运行。

### 备选方案：自有云服务器 + Nginx / frp

- 若有国内云服务器但无 GPU，可在云主机运行 `frps` + Nginx（开启 HTTPS 与 `proxy_buffering off;` 以保证 SSE 流式正常），在本地 GPU 笔记本运行 `frpc` 转发 `127.0.0.1:7860`。
- 若只需长期在线展示「实验看板 + 演示预览」，也可直接把 `course/demo/server.py --demo`（或放入 P1 的 `summary.json`）部署在普通低配云主机，内存占用 < 50MB。

---

## 5. 安全与答辩保活清单

- **只读保护**：演示站仅开放 `GET` 静态/查询接口与 `POST /api/ask`、`/api/ask/stream`、`/api/compare`，所有管理/修改/删除操作均不存在，非法 `POST` 返回 `405`。
- **限流与防打挂**：已内置单 IP 滑动窗口限流（超限返回 `429`）与推理并发信号量（队列满返回 `503`），输入问题限制在 300 字以内。
- **严守项目红线**：
  - 绝不将 `RAGAssets/runtime/`（密钥、数据库、`.env`、日志）提交到 Git 仓库或挂到静态目录。
  - 仅对外暴露 `7860` 演示端口，**不要**将 `8080`（`llama-server`）、`3001`（AnythingLLM 后台）或 `8888`（collector）直接暴露公网。
- **答辩前检查**：
  1. 访问 `https://<你的公网地址>/api/health`，确认 `"status": "ok"`、`"mode": "live"`、`"llm_reachable": true`、`"has_real_experiments": true`。
  2. 测试 1 次单策略 SSE 问答 + 1 次「有无 RAG 双栏对比」+ 切换至「实验对比看板」确认图表和逐题查看器均加载正常。
  3. 电脑插电并关闭系统自动休眠。
