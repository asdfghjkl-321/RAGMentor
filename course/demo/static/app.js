(() => {
  "use strict";

  const state = {
    health: null,
    strategies: [],
    selectedStrategy: "hybrid_top1",
    runs: [],
    currentRun: null,
    sortKey: null,
    sortAsc: false,
    caseConfig: "",
    caseStatus: "all",
    caseQuery: "",
    casePage: 1,
    busy: false,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function escapeRegex(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.classList.add("hidden"), 2400);
  }

  // Highlight matched answer & query terms inside citation text safely (no overlapping tag corruption)
  function renderHighlightedText(rawText, highlights) {
    const text = String(rawText || "");
    if (!Array.isArray(highlights) || highlights.length === 0) {
      return escapeHtml(text);
    }
    const spans = [];
    for (const item of highlights) {
      if (!item || !item.term || item.term.length < 2) continue;
      const re = new RegExp(escapeRegex(item.term), "gi");
      let m;
      while ((m = re.exec(text)) !== null) {
        spans.push({
          start: m.index,
          end: m.index + m[0].length,
          kind: item.kind === "answer" ? "answer" : "query",
          priority: item.kind === "answer" ? 2 : 1,
        });
        if (m.index === re.lastIndex) re.lastIndex++;
      }
    }
    if (spans.length === 0) return escapeHtml(text);

    // Sort by priority desc, length desc, start asc, then pick non-overlapping spans
    spans.sort((a, b) => {
      if (b.priority !== a.priority) return b.priority - a.priority;
      if (b.end - b.start !== a.end - a.start) return b.end - b.start - (a.end - a.start);
      return a.start - b.start;
    });
    const chosen = [];
    for (const sp of spans) {
      const overlaps = chosen.some((c) => !(sp.end <= c.start || sp.start >= c.end));
      if (!overlaps) chosen.push(sp);
    }
    chosen.sort((a, b) => a.start - b.start);

    let out = "";
    let cursor = 0;
    for (const sp of chosen) {
      if (sp.start > cursor) {
        out += escapeHtml(text.slice(cursor, sp.start));
      }
      const cls = sp.kind === "answer" ? "hl-answer" : "hl-query";
      out += `<mark class="${cls}">${escapeHtml(text.slice(sp.start, sp.end))}</mark>`;
      cursor = sp.end;
    }
    if (cursor < text.length) {
      out += escapeHtml(text.slice(cursor));
    }
    return out;
  }

  // ==================== TABS ====================
  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const active = b.dataset.tab === target;
          b.classList.toggle("active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${target}`);
        });
        if (target === "dashboard" && state.runs.length === 0) {
          loadExperiments();
        }
      });
    });
  }

  // ==================== HEALTH & SAMPLES ====================
  async function loadHealthAndSamples() {
    try {
      const [healthRes, sampleRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/samples"),
      ]);
      const health = await healthRes.json();
      const samples = await sampleRes.json();
      state.health = health;

      const engine = health.engine || {};
      state.strategies = engine.strategies || [];

      const badge = $("mode-badge");
      if (engine.mode === "live") {
        badge.className = "pill pill-green";
        badge.textContent = `实时模式 · ${engine.document_count} 篇文档`;
        $("preview-banner").classList.add("hidden");
      } else {
        badge.className = "pill pill-amber";
        badge.textContent = `演示预览 · ${engine.document_count || 0} 篇内置样例`;
        $("preview-banner").classList.remove("hidden");
      }

      renderStrategies();
      renderSamples(samples.questions || []);
    } catch (err) {
      $("mode-badge").className = "pill pill-red";
      $("mode-badge").textContent = "服务连接失败";
    }
  }

  function renderStrategies() {
    const bar = $("strategy-bar");
    bar.innerHTML = state.strategies
      .map((item) => {
        const active = item.id === state.selectedStrategy ? "active" : "";
        return `
          <button type="button" class="strategy-option ${active}" data-strategy="${escapeHtml(item.id)}">
            <div class="strategy-option-title">${escapeHtml(item.label)}</div>
            <div class="strategy-option-desc">${escapeHtml(item.description)}</div>
          </button>
        `;
      })
      .join("");

    bar.querySelectorAll(".strategy-option").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedStrategy = btn.dataset.strategy;
        bar.querySelectorAll(".strategy-option").forEach((b) =>
          b.classList.toggle("active", b.dataset.strategy === state.selectedStrategy)
        );
      });
    });
  }

  function renderSamples(questions) {
    const container = $("sample-chips");
    container.innerHTML = questions
      .map(
        (q) =>
          `<button type="button" class="sample-chip">${escapeHtml(q)}</button>`
      )
      .join("");
    container.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("question-input").value = chip.textContent;
        $("qa-form").dispatchEvent(new Event("submit"));
      });
    });
  }

  // ==================== QA INTERACTION ====================
  function renderCitations(containerEl, citations, idPrefix) {
    if (!Array.isArray(citations) || citations.length === 0) {
      containerEl.innerHTML = `<div class="empty-state">本次回答未使用知识库原文（无 RAG 基线或未检索到相关文档）。</div>`;
      return;
    }
    containerEl.innerHTML = citations
      .map((c) => {
        const scoreTag =
          c.score !== null && c.score !== undefined
            ? `<span class="pill pill-muted">相关度 ${escapeHtml(c.score)}</span>`
            : "";
        return `
          <article class="citation-item" id="${idPrefix}-cite-${c.index}">
            <div class="citation-head">
              <div class="citation-title">
                <span class="cite-rank">${c.index}</span>
                <span>${escapeHtml(c.title)}</span>
              </div>
              <div class="header-meta">
                <code>${escapeHtml(c.source_id)}</code>
                ${scoreTag}
              </div>
            </div>
            <p class="citation-text">${renderHighlightedText(c.text, c.highlights)}</p>
          </article>
        `;
      })
      .join("");
  }

  function renderCiteBar(barEl, citations, idPrefix) {
    if (!Array.isArray(citations) || citations.length === 0) {
      barEl.classList.add("hidden");
      return;
    }
    barEl.classList.remove("hidden");
    barEl.innerHTML =
      `<span>引用出处：</span>` +
      citations
        .map(
          (c) =>
            `<button type="button" class="cite-jump" data-target="${idPrefix}-cite-${c.index}">[${c.index}] ${escapeHtml(c.title)}</button>`
        )
        .join("");
    barEl.querySelectorAll(".cite-jump").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = document.getElementById(btn.dataset.target);
        if (!el) return;
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
        el.classList.remove("flash");
        void el.offsetWidth;
        el.classList.add("flash");
      });
    });
  }

  function setQaError(message) {
    const el = $("qa-error");
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = message;
    el.classList.remove("hidden");
  }

  async function runSingleStream(question, strategy) {
    $("compare-result").classList.add("hidden");
    $("single-result").classList.remove("hidden");
    const bodyEl = $("answer-body");
    bodyEl.textContent = "";
    bodyEl.classList.add("streaming-cursor");
    $("answer-strategy-badge").textContent = strategy;
    $("answer-latency").textContent = "检索与生成中...";
    $("answer-cite-bar").classList.add("hidden");
    $("answer-meta-footer").textContent = "";
    $("citations-list").innerHTML = `<div class="empty-state">正在检索相关中文百科片段...</div>`;

    const res = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, strategy }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
      throw new Error(err.error || `请求失败 (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const handleFrame = (rawFrame) => {
      let eventName = "message";
      const dataLines = [];
      for (const line of rawFrame.split(/\r?\n/)) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      const payload = JSON.parse(dataLines.join("\n"));
      if (eventName === "citations") {
        $("answer-strategy-badge").textContent = payload.strategy_label || payload.strategy;
        renderCitations($("citations-list"), payload.citations, "single");
        renderCiteBar($("answer-cite-bar"), payload.citations, "single");
      } else if (eventName === "token") {
        bodyEl.textContent += payload.text || "";
      } else if (eventName === "done") {
        bodyEl.classList.remove("streaming-cursor");
        bodyEl.textContent = payload.answer || bodyEl.textContent;
        $("answer-latency").textContent = `耗时 ${payload.latency_seconds}s`;
        renderCitations($("citations-list"), payload.citations, "single");
        renderCiteBar($("answer-cite-bar"), payload.citations, "single");
        $("answer-meta-footer").textContent = `模式：${payload.mode === "live" ? "本地实时推理" : "演示预览"} · 命中片段：${(payload.citations || []).length} 段`;
      } else if (eventName === "error") {
        throw new Error(payload.error || "流式生成出错");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const frame of parts) {
        if (frame.trim()) handleFrame(frame);
      }
    }
    if (buffer.trim()) handleFrame(buffer);
    bodyEl.classList.remove("streaming-cursor");
  }

  async function runSingleSync(question, strategy) {
    $("compare-result").classList.add("hidden");
    $("single-result").classList.remove("hidden");
    $("answer-body").textContent = "思考与检索中...";
    $("answer-latency").textContent = "";

    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, strategy }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);

    $("answer-strategy-badge").textContent = data.strategy_label || data.strategy;
    $("answer-latency").textContent = `耗时 ${data.latency_seconds}s`;
    $("answer-body").textContent = data.answer;
    renderCitations($("citations-list"), data.citations, "single");
    renderCiteBar($("answer-cite-bar"), data.citations, "single");
    $("answer-meta-footer").textContent = `模式：${data.mode === "live" ? "本地实时推理" : "演示预览"} · 命中片段：${(data.citations || []).length} 段`;
  }

  async function runCompare(question, strategy) {
    $("single-result").classList.add("hidden");
    $("compare-result").classList.remove("hidden");
    $("cmp-norag-answer").textContent = "正在生成无 RAG 回答...";
    $("cmp-rag-answer").textContent = "正在检索并生成 RAG 回答...";
    $("cmp-norag-latency").textContent = "";
    $("cmp-rag-latency").textContent = "";
    $("cmp-citations-list").innerHTML = `<div class="empty-state">检索中...</div>`;

    const ragStrategy = strategy === "no_rag" ? "hybrid_top1" : strategy;
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, strategy: ragStrategy }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `请求失败 (${res.status})`);

    $("cmp-norag-answer").textContent = data.no_rag.answer;
    $("cmp-norag-latency").textContent = `耗时 ${data.no_rag.latency_seconds}s`;
    $("cmp-rag-badge").textContent = data.rag.strategy_label || data.rag.strategy;
    $("cmp-rag-answer").textContent = data.rag.answer;
    $("cmp-rag-latency").textContent = `耗时 ${data.rag.latency_seconds}s`;
    renderCitations($("cmp-citations-list"), data.rag.citations, "cmp");
    renderCiteBar($("cmp-rag-cite-bar"), data.rag.citations, "cmp");
  }

  function initQaForm() {
    $("qa-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      if (state.busy) return;
      const question = $("question-input").value.trim();
      if (!question) {
        setQaError("请输入问题后再提交。");
        return;
      }
      setQaError("");
      state.busy = true;
      $("ask-btn").disabled = true;
      $("ask-btn").textContent = "生成中...";

      try {
        const compareOn = $("toggle-compare").checked;
        const streamOn = $("toggle-stream").checked;
        if (compareOn) {
          await runCompare(question, state.selectedStrategy);
        } else if (streamOn) {
          await runSingleStream(question, state.selectedStrategy);
        } else {
          await runSingleSync(question, state.selectedStrategy);
        }
      } catch (err) {
        $("answer-body").classList.remove("streaming-cursor");
        setQaError(err.message || "请求失败，请稍后重试。");
      } finally {
        state.busy = false;
        $("ask-btn").disabled = false;
        $("ask-btn").textContent = "提问";
      }
    });
  }

  // ==================== EXPERIMENT DASHBOARD ====================
  async function refreshProgress() {
    const region = $("job-progress");
    try {
      const res = await fetch("/api/progress");
      if (!res.ok) throw new Error();
      const { jobs } = await res.json();
      region.innerHTML = jobs.length ? jobs.map((j) =>
        `<p>${escapeHtml(j.run)} · ${escapeHtml(j.config)} <progress max="${Number(j.total)}" value="${Number(j.done)}"></progress> ${Number(j.done)} / ${Number(j.total)}</p>`
      ).join("") : "<p>没有检测到外置跑批目录。已归档的实验请查看下方表格。</p>";
    } catch {
      region.textContent = "读取进度失败，请稍后刷新。";
    }
  }

  async function loadExperiments() {
    try {
      const res = await fetch("/api/experiments");
      const data = await res.json();
      state.runs = data.runs || [];
      const select = $("run-select");
      if (state.runs.length === 0) {
        select.innerHTML = `<option value="">未找到实验产物</option>`;
        return;
      }
      select.innerHTML = state.runs
        .map((r) => {
          const tag = r.is_sample ? "[示例]" : "[真实]";
          return `<option value="${escapeHtml(r.run_name)}">${tag} ${escapeHtml(r.title)}（${r.total_questions} 题 · ${r.config_count} 组配置）</option>`;
        })
        .join("");

      selectRun(state.runs[0].run_name);
    } catch (err) {
      showToast("加载实验数据失败");
    }
  }

  function selectRun(runName) {
    const run = state.runs.find((r) => r.run_name === runName);
    if (!run) return;
    state.currentRun = run;
    state.sortKey = null;

    const badge = run.is_sample
      ? `<span class="pill pill-amber">演示样例</span>`
      : `<span class="pill pill-green">真实实验产物</span>`;
    $("run-desc").innerHTML = `${badge} <span>${escapeHtml(run.description)}</span>`;
    $("metric-note").textContent = run.metric_note || "";

    renderKpis(run);
    renderMetricsBarChart(run.configs);
    renderLatencyScatterChart(run.configs);
    renderMetricsTable(run.configs);
    setupCaseInspector(run);
  }

  function renderKpis(run) {
    const bestF1 = run.highlights?.best_f1;
    const bestEm = run.highlights?.best_em;
    const gain = run.highlights?.f1_gain_over_no_rag;
    const bestHit = run.configs
      .filter((c) => c.retrieval_hit_at_k_percent !== null)
      .reduce((acc, c) => Math.max(acc, c.retrieval_hit_at_k_percent), -1);

    $("kpi-grid").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">最佳字符 F1</div>
        <div class="kpi-value accent-green">${bestF1 ? bestF1.value.toFixed(1) + "%" : "—"}</div>
        <div class="kpi-sub">${bestF1 ? escapeHtml(bestF1.label) : ""}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">最佳精确匹配 (EM)</div>
        <div class="kpi-value accent-blue">${bestEm ? bestEm.value.toFixed(1) + "%" : "—"}</div>
        <div class="kpi-sub">${bestEm ? escapeHtml(bestEm.label) : ""}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">相对无 RAG F1 提升</div>
        <div class="kpi-value">${gain !== null && gain !== undefined ? "+" + gain.toFixed(1) + " pt" : "—"}</div>
        <div class="kpi-sub">${bestHit >= 0 ? `最高检索 Hit@K：${bestHit.toFixed(1)}%` : "纯生成对比"}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">评测规模</div>
        <div class="kpi-value">${run.total_questions} 题</div>
        <div class="kpi-sub">${escapeHtml(run.dataset)} · ${run.config_count} 组配置</div>
      </div>
    `;
  }

  function renderMetricsBarChart(configs) {
    const host = $("chart-metrics");
    if (!configs.length) {
      host.innerHTML = `<div class="empty-state">暂无可视化数据</div>`;
      return;
    }
    const width = Math.max(540, configs.length * 82 + 80);
    const height = 290;
    const pad = { top: 24, right: 18, bottom: 72, left: 42 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const gridLines = [0, 25, 50, 75, 100]
      .map((v) => {
        const y = pad.top + plotH * (1 - v / 100);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />
          <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${v}</text>
        `;
      })
      .join("");

    const groupW = plotW / configs.length;
    const barW = Math.min(18, (groupW - 16) / 3);

    const bars = configs
      .map((cfg, idx) => {
        const cx = pad.left + idx * groupW + groupW / 2;
        const series = [
          { val: cfg.exact_match_percent, color: "#2563eb", name: "EM" },
          { val: cfg.character_f1_percent, color: "#10b981", name: "F1" },
          { val: cfg.retrieval_hit_at_k_percent, color: "#f59e0b", name: "Hit@K" },
        ];
        const totalBarsW = series.length * barW + (series.length - 1) * 3;
        const startX = cx - totalBarsW / 2;

        const rects = series
          .map((s, sIdx) => {
            if (s.val === null || s.val === undefined) return "";
            const h = (Math.max(0, Math.min(100, s.val)) / 100) * plotH;
            const x = startX + sIdx * (barW + 3);
            const y = pad.top + plotH - h;
            return `
              <g>
                <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="3" fill="${s.color}">
                  <title>${escapeHtml(cfg.label)} · ${s.name}: ${s.val.toFixed(1)}%</title>
                </rect>
                <text x="${x + barW / 2}" y="${y - 4}" text-anchor="middle" font-size="9.5" fill="#334155">${s.val.toFixed(0)}</text>
              </g>
            `;
          })
          .join("");

        const shortName = cfg.name.length > 14 ? cfg.name.slice(0, 13) + "…" : cfg.name;
        return `
          <g>
            ${rects}
            <text x="${cx}" y="${pad.top + plotH + 16}" text-anchor="end" transform="rotate(-24 ${cx} ${pad.top + plotH + 16})" font-size="11" fill="#334155">${escapeHtml(shortName)}</text>
          </g>
        `;
      })
      .join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="核心指标对比柱状图">
        ${gridLines}
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="#94a3b8" />
        ${bars}
      </svg>
    `;
  }

  function renderLatencyScatterChart(configs) {
    const host = $("chart-latency");
    const pts = configs.filter(
      (c) => typeof c.avg_latency_seconds === "number" && c.avg_latency_seconds > 0
    );
    if (!pts.length) {
      host.innerHTML = `<div class="empty-state">当前实验产物未包含单题延迟字段（需要 predictions.jsonl 或 avg_latency_seconds）。</div>`;
      return;
    }

    const width = 460;
    const height = 290;
    const pad = { top: 24, right: 26, bottom: 44, left: 48 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxLat = Math.max(...pts.map((p) => p.avg_latency_seconds)) * 1.15;
    const xScale = (v) => pad.left + (v / maxLat) * plotW;
    const yScale = (v) => pad.top + plotH * (1 - v / 100);

    const yGrid = [0, 25, 50, 75, 100]
      .map((v) => {
        const y = yScale(v);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3" />
          <text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#64748b">${v}%</text>
        `;
      })
      .join("");

    const xTicks = [0, 0.25, 0.5, 0.75, 1]
      .map((f) => {
        const val = maxLat * f;
        const x = xScale(val);
        return `
          <line x1="${x}" y1="${pad.top}" x2="${x}" y2="${pad.top + plotH}" stroke="#f1f5f9" />
          <text x="${x}" y="${pad.top + plotH + 18}" text-anchor="middle" font-size="11" fill="#64748b">${val.toFixed(1)}s</text>
        `;
      })
      .join("");

    const bestF1 = Math.max(...pts.map((p) => p.character_f1_percent));
    const dots = pts
      .map((p) => {
        const x = xScale(p.avg_latency_seconds);
        const y = yScale(p.character_f1_percent);
        const isBest = p.character_f1_percent === bestF1;
        const color = p.name === "no_rag" ? "#94a3b8" : isBest ? "#10b981" : "#2563eb";
        const anchor = x > width - 110 ? "end" : "start";
        const dx = anchor === "end" ? -10 : 10;
        return `
          <g>
            <circle cx="${x}" cy="${y}" r="${isBest ? 7 : 5.5}" fill="${color}" stroke="#fff" stroke-width="2">
              <title>${escapeHtml(p.label)}: F1 ${p.character_f1_percent.toFixed(1)}%, 平均延迟 ${p.avg_latency_seconds.toFixed(3)}s</title>
            </circle>
            <text x="${x + dx}" y="${y + (isBest ? -10 : p.name === "hybrid_top4" ? 29 : 15)}" text-anchor="${anchor}" font-size="10.5" font-weight="${isBest ? 700 : 500}" fill="#1e293b">${escapeHtml(p.name)}</text>
          </g>
        `;
      })
      .join("");

    host.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="F1与延迟权衡散点图">
        ${yGrid}
        ${xTicks}
        <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="#94a3b8" />
        <line x1="${pad.left}" y1="${pad.top}" x2="${pad.left}" y2="${pad.top + plotH}" stroke="#94a3b8" />
        <text x="${pad.left + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="11.5" fill="#475569">平均单题延迟 (秒)</text>
        ${dots}
      </svg>
    `;
  }

  function renderMetricsTable(configs) {
    const rows = [...configs];
    if (state.sortKey) {
      const key = state.sortKey;
      const dir = state.sortAsc ? 1 : -1;
      rows.sort((a, b) => {
        const av = a[key];
        const bv = b[key];
        if (av === null || av === undefined) return 1;
        if (bv === null || bv === undefined) return -1;
        if (typeof av === "string") return av.localeCompare(bv) * dir;
        return (av - bv) * dir;
      });
    }

    const bestEm = Math.max(...configs.map((c) => c.exact_match_percent));
    const bestF1 = Math.max(...configs.map((c) => c.character_f1_percent));

    $("metrics-tbody").innerHTML = rows
      .map((c) => {
        const emCls = c.exact_match_percent === bestEm ? "num best-cell" : "num";
        const f1Cls = c.character_f1_percent === bestF1 ? "num best-cell" : "num";
        const hitStr =
          c.retrieval_hit_at_k_percent !== null && c.retrieval_hit_at_k_percent !== undefined
            ? c.retrieval_hit_at_k_percent.toFixed(2)
            : "—";
        const latStr =
          c.avg_latency_seconds !== null && c.avg_latency_seconds !== undefined
            ? c.avg_latency_seconds.toFixed(2)
            : "—";
        return `
          <tr>
            <td><strong>${escapeHtml(c.label)}</strong> <span class="meta-text">(${escapeHtml(c.name)})</span></td>
            <td class="${emCls}">${c.exact_match_percent.toFixed(2)}</td>
            <td class="${f1Cls}">${c.character_f1_percent.toFixed(2)}</td>
            <td class="num">${hitStr}</td>
            <td class="num">${latStr}</td>
            <td class="num">${c.prediction_records} / ${c.total_questions}</td>
          </tr>
        `;
      })
      .join("");
  }

  function setupCaseInspector(run) {
    const withPreds = run.configs.filter((c) => c.has_predictions);
    const section = $("cases-section");
    if (!withPreds.length) {
      section.classList.add("hidden");
      return;
    }
    section.classList.remove("hidden");
    const sel = $("case-config-select");
    sel.innerHTML = withPreds
      .map((c) => `<option value="${escapeHtml(c.name)}">${escapeHtml(c.label)} (${escapeHtml(c.name)})</option>`)
      .join("");
    state.caseConfig = withPreds[0].name;
    state.caseStatus = "all";
    state.caseQuery = "";
    state.casePage = 1;
    $("case-search").value = "";
    document.querySelectorAll("#case-status-filters .filter-pill").forEach((p) =>
      p.classList.toggle("active", p.dataset.status === "all")
    );
    loadCases();
  }

  let caseRequest = 0;
  async function loadCases() {
    const request = ++caseRequest;
    if (!state.currentRun || !state.caseConfig) return;
    const params = new URLSearchParams({
      config: state.caseConfig,
      status: state.caseStatus,
      q: state.caseQuery,
      page: String(state.casePage),
      page_size: "10",
    });
    const url = `/api/experiments/${encodeURIComponent(state.currentRun.run_name)}/cases?${params}`;
    const listEl = $("cases-list");
    listEl.innerHTML = `<div class="empty-state">加载逐题记录中...</div>`;

    try {
      const res = await fetch(url);
      const data = await res.json();
      if (request !== caseRequest) return;
      if (!res.ok) throw new Error(data.error || "加载失败");

      const st = data.stats || {};
      $("case-stats-pills").innerHTML = `
        <span class="pill pill-muted">总计 ${st.total ?? 0}</span>
        <span class="pill pill-green">EM ${st.em ?? 0}</span>
        <span class="pill pill-amber">未完全匹配 ${st.miss ?? 0}</span>
        <span class="pill pill-red">检索未命中 ${st.no_hit ?? 0}</span>
      `;

      if (!data.cases.length) {
        listEl.innerHTML = `<div class="empty-state">当前筛选条件下无匹配题目。</div>`;
      } else {
        listEl.innerHTML = data.cases
          .map((item) => {
            const emBadge =
              item.exact_match === true
                ? `<span class="pill pill-green">EM 命中</span>`
                : item.exact_match === false
                ? `<span class="pill pill-amber">EM 未命中</span>`
                : "";
            const f1Badge =
              item.character_f1_percent !== null && item.character_f1_percent !== undefined
                ? `<span class="pill pill-indigo">F1 ${item.character_f1_percent}%</span>`
                : "";
            const hitBadge =
              item.retrieval_hit === true
                ? `<span class="pill pill-green">检索命中</span>`
                : item.retrieval_hit === false
                ? `<span class="pill pill-red">检索未命中</span>`
                : "";
            const latBadge =
              item.latency_seconds !== null && item.latency_seconds !== undefined
                ? `<span class="meta-text">${item.latency_seconds}s</span>`
                : "";

            const goldSet = new Set(item.gold_source_ids || []);
            const srcTags = (item.retrieved_source_ids || [])
              .map((sid) => {
                const cls = goldSet.has(sid) ? "pill pill-green" : "pill pill-muted";
                return `<span class="${cls}">${escapeHtml(sid)}</span>`;
              })
              .join("");

            return `
              <article class="case-card">
                <div class="case-top">
                  <code>${escapeHtml(item.question_id)}</code>
                  <div class="header-meta">${emBadge}${f1Badge}${hitBadge}${latBadge}</div>
                </div>
                <div class="case-q">${escapeHtml(item.question || "（未提供题干，请挂载 gold.jsonl）")}</div>
                <div class="case-answers">
                  <div class="case-box">
                    <div class="case-box-label">模型预测</div>
                    <div>${escapeHtml(item.answer)}</div>
                  </div>
                  <div class="case-box">
                    <div class="case-box-label">标准参考答案</div>
                    <div>${escapeHtml([...new Set(item.references || [])].join(" / ") || "—")}</div>
                  </div>
                </div>
                <div class="case-sources">
                  <span>检索来源：</span>
                  ${srcTags || "<span>无</span>"}
                </div>
              </article>
            `;
          })
          .join("");
      }

      $("page-indicator").textContent = `第 ${data.page} / ${data.total_pages} 页（共 ${data.filtered_total} 条）`;
      $("btn-prev-page").disabled = data.page <= 1;
      $("btn-next-page").disabled = data.page >= data.total_pages;
    } catch (err) {
      listEl.innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
    }
  }

  function initDashboardEvents() {
    $("run-select").addEventListener("change", (e) => selectRun(e.target.value));

    document.querySelectorAll("#metrics-table th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        if (!state.currentRun) return;
        const key = th.dataset.sort;
        if (state.sortKey === key) state.sortAsc = !state.sortAsc;
        else {
          state.sortKey = key;
          state.sortAsc = key === "name" || key === "avg_latency_seconds";
        }
        renderMetricsTable(state.currentRun.configs);
      });
    });

    $("btn-copy-md").addEventListener("click", async () => {
      if (!state.currentRun) return;
      const lines = [
        "| 配置 | EM (%) | 字符 F1 (%) | Hit@K (%) | 平均延迟 (s) | 题数 |",
        "|---|---:|---:|---:|---:|---:|",
      ];
      for (const c of state.currentRun.configs) {
        const hit = c.retrieval_hit_at_k_percent !== null ? c.retrieval_hit_at_k_percent.toFixed(2) : "—";
        const lat = c.avg_latency_seconds !== null ? c.avg_latency_seconds.toFixed(2) : "—";
        lines.push(
          `| ${c.label} (\`${c.name}\`) | ${c.exact_match_percent.toFixed(2)} | ${c.character_f1_percent.toFixed(2)} | ${hit} | ${lat} | ${c.prediction_records} |`
        );
      }
      const md = lines.join("\n");
      try {
        await navigator.clipboard.writeText(md);
        showToast("已复制 Markdown 对比表到剪贴板");
      } catch {
        showToast("复制失败，请手动使用导出 CSV");
      }
    });

    $("btn-export-csv").addEventListener("click", () => {
      if (!state.currentRun) return;
      const header = ["config", "label", "exact_match_percent", "character_f1_percent", "retrieval_hit_at_k_percent", "avg_latency_seconds", "prediction_records", "total_questions"];
      const lines = [header.join(",")];
      for (const c of state.currentRun.configs) {
        lines.push(
          [
            c.name,
            `"${String(c.label).replace(/"/g, '""')}"`,
            c.exact_match_percent,
            c.character_f1_percent,
            c.retrieval_hit_at_k_percent ?? "",
            c.avg_latency_seconds ?? "",
            c.prediction_records,
            c.total_questions,
          ].join(",")
        );
      }
      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${state.currentRun.run_name}-metrics.csv`;
      a.click();
      URL.revokeObjectURL(url);
      showToast("已导出 CSV 指标表");
    });

    $("batch-monitor").addEventListener("toggle", () => {
      if ($("batch-monitor").open) refreshProgress();
    });
    $("refresh-progress").addEventListener("click", refreshProgress);
    $("case-config-select").addEventListener("change", (e) => {
      state.caseConfig = e.target.value;
      state.casePage = 1;
      loadCases();
    });

    document.querySelectorAll("#case-status-filters .filter-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.caseStatus = pill.dataset.status;
        state.casePage = 1;
        document.querySelectorAll("#case-status-filters .filter-pill").forEach((p) =>
          p.classList.toggle("active", p.dataset.status === state.caseStatus)
        );
        loadCases();
      });
    });

    let searchTimer = null;
    $("case-search").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        state.caseQuery = e.target.value.trim();
        state.casePage = 1;
        loadCases();
      }, 220);
    });

    $("btn-prev-page").addEventListener("click", () => {
      if (state.casePage > 1) {
        state.casePage--;
        loadCases();
      }
    });
    $("btn-next-page").addEventListener("click", () => {
      state.casePage++;
      loadCases();
    });
  }

  // ==================== BOOTSTRAP ====================
  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initQaForm();
    initDashboardEvents();
    loadHealthAndSamples();
  });
})();
