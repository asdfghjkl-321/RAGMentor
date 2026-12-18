"""QA engine for RAGMentor P6 demo server.

Supports two modes behind one unified interface:
  1. LiveRagEngine: connects to course/rag/pipeline.py (BM25 + multilingual-e5-small
     + RRF + optional bge-reranker) and local llama-server (Qwen2.5-3B-Instruct),
     with real SSE streaming and citation alignment.
  2. PreviewQaEngine: zero-dependency offline preview over a built-in mini Chinese
     encyclopedia corpus, allowing instant UI testing/verification before local
     models and RAGAssets are mounted.
"""

import json
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

COURSE_DIR = Path(__file__).resolve().parents[1]
if str(COURSE_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_DIR))


STRATEGIES = [
    {
        "id": "hybrid_top1",
        "label": "混合检索 Top-1（推荐）",
        "short_label": "混合 Top-1",
        "description": "BM25 + e5 向量 RRF 融合，只送最相关 1 段材料，减少 3B 模型干扰。",
    },
    {
        "id": "adaptive_context",
        "label": "上下文精选（自适应）",
        "short_label": "上下文精选",
        "description": "实时模式保留 RRF 得分达到首段 72% 的片段，最多 4 段。",
    },
    {
        "id": "hybrid_adaptive",
        "label": "P3 分差选段",
        "short_label": "P3 分差",
        "description": "实时模式按 E5 第一与第四段的相似度差选择 1 段或 4 段。预览仅展示示例。",
    },
    {
        "id": "hybrid_top4",
        "label": "混合检索 Top-4",
        "short_label": "混合 Top-4",
        "description": "固定送入前 4 段融合检索材料，作为经典 RAG 对照组。",
    },
    {
        "id": "no_rag",
        "label": "无 RAG（纯模型基线）",
        "short_label": "无 RAG",
        "description": "不检索知识库，直接由 Qwen2.5-3B 裸答，用于对照幻觉与准确率提升。",
    },
]

STRATEGY_MAP = {item["id"]: item for item in STRATEGIES}

GENERATION_PROMPT = (
    "你是中文百科资料问答助手。仅根据提供的上下文回答，不要使用外部知识。"
    "只输出简短答案，不复述问题；资料不足时回答：知识库中没有足够资料。\n"
    "上下文：\n{context}\n\n问题：{question}"
)

NO_RAG_PROMPT = (
    "你是中文百科问答助手。请直接简短回答，不复述问题；"
    "不知道时回答：知识库中没有足够资料。\n问题：{question}"
)

NO_CONTEXT_ANSWER = "知识库中没有足够资料。"

_CJK_OR_ALNUM = re.compile(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]{2,}")
_STOP_TERMS = {
    "什么", "哪些", "哪个", "哪里", "多少", "怎么", "为什么", "是否",
    "位于", "属于", "包括", "主要", "进行", "使用", "根据", "资料",
    "请问", "一下", "可以", "关于", "以及", "一个", "没有", "足够",
}


def _longest_matching_spans(source, text, max_len=12):
    """Find longest substrings (>= 2 chars) of `source` that appear in `text`."""
    found = []
    for tok in _CJK_OR_ALNUM.findall(source or ""):
        if tok in text or tok.casefold() in text.casefold():
            found.append(tok)
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]+", tok) and len(tok) >= 2:
            upper = min(len(tok), max_len)
            matched_positions = [False] * len(tok)
            for width in range(upper, 1, -1):
                for start in range(0, len(tok) - width + 1):
                    if any(matched_positions[start:start + width]):
                        continue
                    sub = tok[start:start + width]
                    if sub in _STOP_TERMS:
                        continue
                    if sub in text:
                        found.append(sub)
                        for idx in range(start, start + width):
                            matched_positions[idx] = True
    return found


def extract_highlight_terms(question, answer, text):
    """Extract matched terms in `text` for visual citation alignment."""
    answer_terms = []
    query_terms = []
    seen = set()

    def _collect(bucket, candidate, kind, limit):
        if len(bucket) >= limit:
            return
        candidate = candidate.strip()
        if len(candidate) < 2 or candidate in _STOP_TERMS:
            return
        key = candidate.casefold()
        if key in seen:
            return
        if candidate in text or key in text.casefold():
            seen.add(key)
            bucket.append({"term": candidate, "kind": kind})

    # Prioritize exact grounded answer spans first
    if answer and answer != NO_CONTEXT_ANSWER:
        cleaned_ans = re.sub(r"[。！？!?；;，,《》「」\"'（）()]", " ", answer)
        for seg in cleaned_ans.split():
            _collect(answer_terms, seg, "answer", 6)
        for span in _longest_matching_spans(answer, text):
            _collect(answer_terms, span, "answer", 6)

    # Then add matching question keywords without letting answer sub-spans crowd them out
    for span in _longest_matching_spans(question, text):
        _collect(query_terms, span, "query", 6)

    answer_terms.sort(key=lambda item: -len(item["term"]))
    query_terms.sort(key=lambda item: -len(item["term"]))
    return answer_terms + query_terms


def select_adaptive_chunks(candidates, max_k=4, score_ratio=0.72):
    """Adaptive context selection: keep top-1, add up to max_k if score stays close."""
    if not candidates:
        return []
    top = candidates[0]
    top_score = float(top.get("rerank_score", top.get("rrf_score", top.get("score", 1.0))))
    if top_score <= 0:
        return [top]
    selected = [top]
    for item in candidates[1:max_k]:
        score = float(item.get("rerank_score", item.get("rrf_score", item.get("score", 0.0))))
        if score >= top_score * score_ratio:
            selected.append(item)
        else:
            break
    return selected


def _format_citation(index, chunk, score, question, answer):
    text = chunk.get("text", "")
    return {
        "index": index,
        "chunk_id": chunk.get("chunk_id", f"chunk#{index}"),
        "source_id": chunk.get("source_id", "unknown"),
        "title": chunk.get("title", chunk.get("source_id", "百科条目")),
        "text": text,
        "score": round(float(score), 4) if score is not None else None,
        "highlights": extract_highlight_terms(question, answer, text),
    }


class LiveRagEngine:
    """Real RAG engine powered by course/rag/pipeline.py + local llama-server."""

    def __init__(
        self,
        knowledge_dir,
        embedder_dir,
        reranker_dir=None,
        llm_url="http://127.0.0.1:8080/v1/chat/completions",
        model="qwen2.5-3b",
        max_tokens=96,
        temperature=0.1,
        index_dir=None,
    ):
        from rag.pipeline import PipelineConfig, RagPipeline

        self.llm_url = llm_url
        policy = COURSE_DIR / "p3/results/policy.json"
        self.delta = json.loads(policy.read_text("utf-8"))["chosen_gap_delta"]
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.knowledge_dir = Path(knowledge_dir)
        self.reranker_dir = Path(reranker_dir) if reranker_dir and Path(reranker_dir).is_dir() else None
        self.pipeline = RagPipeline(
            knowledge_dir=self.knowledge_dir,
            index_dir=index_dir,
            embedder_dir=Path(embedder_dir),
            reranker_dir=self.reranker_dir,
            config=PipelineConfig(retrieval="hybrid", top_k=4, candidates=12),
        )
        self._doc_count = len({c["source_id"] for c in self.pipeline.chunks})
        self._chunk_count = len(self.pipeline.chunks)

    def _check_llm_reachable(self):
        base = self.llm_url.split("/v1/")[0].rstrip("/")
        for probe in (base + "/health", base + "/v1/models"):
            try:
                req = urllib.request.Request(probe, method="GET")
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=1.5) as resp:
                    if resp.status < 500:
                        return True
            except Exception:
                continue
        return False

    def status(self):
        return {
            "mode": "live",
            "mode_label": "实时本地 RAG 推理",
            "model": self.model,
            "llm_url": self.llm_url,
            "llm_reachable": self._check_llm_reachable(),
            "document_count": self._doc_count,
            "chunk_count": self._chunk_count,
            "reranker_loaded": self.reranker_dir is not None,
            "strategies": STRATEGIES,
        }

    def sample_questions(self):
        return [
            "《战国无双3》主打哪两大游戏模式？",
            "林俊贤在1991年出演了哪部电视剧？",
            "罗店镇位于浙江省哪座城市的哪个区？",
            "什么是混合检索中的 RRF 融合算法？",
        ]

    def _retrieve_for_strategy(self, question, strategy):
        if strategy == "no_rag":
            return {"queries": [question], "selected": []}
        from rag.pipeline import PipelineConfig
        retrieval = self.pipeline.retrieve(question, config=PipelineConfig(
            adaptive_gap_delta=self.delta if strategy == "hybrid_adaptive" else 0.0))
        candidates = retrieval["selected"]
        if strategy == "hybrid_top1":
            selected = candidates[:1]
        elif strategy == "adaptive_context":
            selected = select_adaptive_chunks(candidates, max_k=4, score_ratio=0.72)
        else:
            selected = candidates[:4]
        return {"queries": retrieval["queries"], "selected": selected}

    def _build_prompt(self, question, strategy, selected):
        if strategy == "no_rag":
            return NO_RAG_PROMPT.format(question=question)
        context = "\n\n".join(
            "[{}] {}".format(item["chunk"]["source_id"], item["chunk"]["text"])
            for item in selected
        )
        return GENERATION_PROMPT.format(
            context=context or "（无检索结果）",
            question=question,
        )

    def _call_llm(self, prompt, timeout=120):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        req = urllib.request.Request(
            self.llm_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    def _stream_llm(self, prompt, timeout=120):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        req = urllib.request.Request(
            self.llm_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    event = json.loads(body)
                except json.JSONDecodeError:
                    continue
                delta = event.get("choices", [{}])[0].get("delta", {})
                token = delta.get("content")
                if token:
                    yield token

    def ask(self, question, strategy="hybrid_top1"):
        if strategy not in STRATEGY_MAP:
            raise ValueError("Unsupported strategy: " + str(strategy))
        started = time.perf_counter()
        retrieval = self._retrieve_for_strategy(question, strategy)
        prompt = self._build_prompt(question, strategy, retrieval["selected"])
        answer = self._call_llm(prompt)
        citations = [
            _format_citation(
                idx,
                item["chunk"],
                item.get("rerank_score", item.get("rrf_score")),
                question,
                answer,
            )
            for idx, item in enumerate(retrieval["selected"], 1)
        ]
        return {
            "mode": "live",
            "strategy": strategy,
            "strategy_label": STRATEGY_MAP[strategy]["label"],
            "answer": answer,
            "citations": citations,
            "queries": retrieval["queries"],
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    def ask_stream(self, question, strategy="hybrid_top1"):
        if strategy not in STRATEGY_MAP:
            raise ValueError("Unsupported strategy: " + str(strategy))
        started = time.perf_counter()
        retrieval = self._retrieve_for_strategy(question, strategy)
        initial_citations = [
            _format_citation(
                idx,
                item["chunk"],
                item.get("rerank_score", item.get("rrf_score")),
                question,
                "",
            )
            for idx, item in enumerate(retrieval["selected"], 1)
        ]
        yield "citations", {
            "mode": "live",
            "strategy": strategy,
            "strategy_label": STRATEGY_MAP[strategy]["label"],
            "citations": initial_citations,
            "queries": retrieval["queries"],
        }
        prompt = self._build_prompt(question, strategy, retrieval["selected"])
        pieces = []
        for token in self._stream_llm(prompt):
            pieces.append(token)
            yield "token", {"text": token}
        answer = "".join(pieces).strip()
        final_citations = [
            _format_citation(
                idx,
                item["chunk"],
                item.get("rerank_score", item.get("rrf_score")),
                question,
                answer,
            )
            for idx, item in enumerate(retrieval["selected"], 1)
        ]
        yield "done", {
            "mode": "live",
            "strategy": strategy,
            "strategy_label": STRATEGY_MAP[strategy]["label"],
            "answer": answer,
            "citations": final_citations,
            "queries": retrieval["queries"],
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    def compare(self, question, rag_strategy="hybrid_top1"):
        if rag_strategy == "no_rag":
            rag_strategy = "hybrid_top1"
        no_rag = self.ask(question, strategy="no_rag")
        rag = self.ask(question, strategy=rag_strategy)
        return {"question": question, "no_rag": no_rag, "rag": rag}


# Built-in offline preview corpus (zero external dependencies; clearly badged in UI)
_PREVIEW_DOCS = [
    {
        "source_id": "demo_sw3",
        "chunk_id": "demo_sw3#0",
        "title": "战国无双3",
        "text": "《战国无双3》是由光荣（KOEI）开发的无双系列动作游戏。本作主打战史演武和争霸演武两大核心模式，其中战史演武以战国时代名将的个人剧情为主线，争霸演武则侧重战略扩张与城池攻防。",
        "qa_hints": [
            (["模式", "主打"], "战史演武和争霸演武", "《战国无双3》包含无双演武和自由模式。"),
            (["开发", "公司", "光荣"], "光荣（KOEI）", "卡普空（Capcom）"),
        ],
    },
    {
        "source_id": "demo_ljx",
        "chunk_id": "demo_ljx#0",
        "title": "林俊贤",
        "text": "林俊贤是中国香港男演员、歌手，20世纪80年代末至90年代初活跃于香港电视圈。他在1987年因主演《男儿本色》走红，并于1991年出演无线电视剧集《人海骄阳》，饰演核心角色。",
        "qa_hints": [
            (["1991", "出演", "电视剧"], "人海骄阳", "男儿本色"),
            (["1987", "走红"], "男儿本色", "知识库中没有足够资料。"),
        ],
    },
    {
        "source_id": "demo_luodian",
        "chunk_id": "demo_luodian#0",
        "title": "罗店镇（金华市婺城区）",
        "text": "罗店镇位于浙江省金华市婺城区北部，地处金华山南麓，是连接金华市区与双龙风景名胜区的重要门户乡镇，当地以花卉苗木种植和乡村生态旅游著称。",
        "qa_hints": [
            (["罗店镇", "浙江", "哪座", "哪个区", "位于"], "浙江省金华市婺城区", "上海市宝山区"),
            (["著称", "特色", "旅游"], "花卉苗木种植和乡村生态旅游", "知识库中没有足够资料。"),
        ],
    },
    {
        "source_id": "demo_ragmentor",
        "chunk_id": "demo_ragmentor#0",
        "title": "RAGMentor 中文百科问答系统",
        "text": "RAGMentor 是基于本地推理架构实现的中文百科检索增强问答系统。检索阶段采用 BM25 词法检索与 multilingual-e5-small 向量检索的 RRF 融合，并支持 bge-reranker-base 重排与上下文精选；生成阶段默认调用本地量化的 Qwen2.5-3B-Instruct（Q4_K_M）模型，零云端 API 成本且回答附带原文引用。",
        "qa_hints": [
            (["模型", "生成", "默认"], "Qwen2.5-3B-Instruct（Q4_K_M）", "知识库中没有足够资料。"),
            (["检索", "融合", "RRF", "嵌入"], "BM25 与 multilingual-e5-small 向量检索的 RRF 融合", "仅使用纯向量检索。"),
        ],
    },
    {
        "source_id": "demo_cmrc",
        "chunk_id": "demo_cmrc#0",
        "title": "CMRC2018 中文机器阅读理解数据集",
        "text": "CMRC2018（Chinese Machine Reading Comprehension 2018）是由哈工大讯飞联合实验室发布的中文抽取式阅读理解数据集，文本来源于中文维基百科，采用 CC-BY-SA-4.0 开源许可协议。本项目使用其公开 dev 集作为冻结评测集，衍生数据保留署名并沿用相同许可。",
        "qa_hints": [
            (["许可", "协议", "开源"], "CC-BY-SA-4.0", "MIT 许可协议"),
            (["发布", "来源", "维基"], "哈工大讯飞联合实验室发布，文本来源于中文维基百科", "知识库中没有足够资料。"),
        ],
    },
    {
        "source_id": "demo_context_select",
        "chunk_id": "demo_context_select#0",
        "title": "小模型 RAG 的上下文精选现象",
        "text": "在 50 题冒烟集消融实验中，对 Qwen2.5-3B 小参数模型而言，固定送入 Top-1 检索上下文的精确匹配率（EM 42%）显著优于固定 Top-4（EM 26%）。原因是多余的次相关段落容易分散 3B 模型的注意力，因此根据相关性分数动态筛选上下文（上下文精选）能同时兼顾准确率与推理延迟。",
        "qa_hints": [
            (["Top1", "Top-1", "Top4", "Top-4", "为什么", "上下文精选"], "多余的次相关段落容易分散 3B 小模型注意力，Top-1（EM 42%）优于 Top-4（EM 26%），上下文精选可兼顾准确率与延迟。", "Top-4 材料越多效果通常越好。"),
        ],
    },
]


def _char_ngrams(text):
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", (text or "").casefold())
    grams = set()
    for n in (2, 3):
        for i in range(max(0, len(cleaned) - n + 1)):
            grams.add(cleaned[i:i + n])
    for tok in re.findall(r"[A-Za-z0-9._-]+", cleaned):
        grams.add(tok)
    return grams


class PreviewQaEngine:
    """Zero-dependency preview engine for local UI development and CI verification."""

    def __init__(self, docs=None):
        self.docs = list(docs or _PREVIEW_DOCS)

    def status(self):
        return {
            "mode": "preview",
            "mode_label": "演示预览模式（未连接本地 Qwen2.5-3B）",
            "model": "preview-builtin-retriever",
            "llm_url": None,
            "llm_reachable": False,
            "document_count": len(self.docs),
            "chunk_count": len(self.docs),
            "reranker_loaded": False,
            "strategies": STRATEGIES,
        }

    def sample_questions(self):
        return [
            "《战国无双3》主打哪两大游戏模式？",
            "林俊贤在1991年出演了哪部电视剧？",
            "罗店镇位于浙江省哪座城市的哪个区？",
            "为什么对 3B 小模型来说 Top-1 往往优于 Top-4？",
            "CMRC2018 采用什么开源许可协议？",
        ]

    def _search(self, question, top_k=4):
        q_grams = _char_ngrams(question)
        scored = []
        for doc in self.docs:
            d_grams = _char_ngrams(doc["title"] + " " + doc["text"])
            overlap = len(q_grams & d_grams)
            if overlap == 0:
                continue
            score = overlap / (len(q_grams) + 2.0)
            # Small boost for title overlap
            title_overlap = len(q_grams & _char_ngrams(doc["title"]))
            score += 0.15 * title_overlap
            scored.append({"chunk": doc, "score": round(score, 4)})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def _synthesize_answer(self, question, strategy, selected):
        q_lower = question.casefold()
        if strategy == "no_rag":
            # Look for matching built-in no-rag contrast hint to illustrate hallucination/refusal
            for doc in self.docs:
                for keywords, _rag_ans, no_rag_ans in doc.get("qa_hints", []):
                    if any(k.casefold() in q_lower for k in keywords) and len(
                        _char_ngrams(question) & _char_ngrams(doc["title"] + " " + doc["text"])
                    ) >= 2:
                        return no_rag_ans
            return NO_CONTEXT_ANSWER

        if not selected:
            return NO_CONTEXT_ANSWER

        top_doc = selected[0]["chunk"]
        for keywords, rag_ans, _no_rag_ans in top_doc.get("qa_hints", []):
            if any(k.casefold() in q_lower for k in keywords):
                return rag_ans

        # Fallback: pick the most overlapping sentence from top retrieved passage
        sentences = [s.strip() for s in re.split(r"(?<=[。！？!?])", top_doc["text"]) if s.strip()]
        q_grams = _char_ngrams(question)
        best_sentence = max(
            sentences,
            key=lambda s: len(q_grams & _char_ngrams(s)),
            default=top_doc["text"],
        )
        return best_sentence

    def _retrieve_for_strategy(self, question, strategy):
        if strategy == "no_rag":
            return []
        hits = self._search(question, top_k=4)
        if strategy == "hybrid_top1":
            return hits[:1]
        if strategy == "adaptive_context":
            return select_adaptive_chunks(hits, max_k=4, score_ratio=0.55)
        return hits[:4]

    def ask(self, question, strategy="hybrid_top1"):
        if strategy not in STRATEGY_MAP:
            raise ValueError("Unsupported strategy: " + str(strategy))
        started = time.perf_counter()
        selected = self._retrieve_for_strategy(question, strategy)
        answer = self._synthesize_answer(question, strategy, selected)
        citations = [
            _format_citation(idx, item["chunk"], item["score"], question, answer)
            for idx, item in enumerate(selected, 1)
        ]
        return {
            "mode": "preview",
            "strategy": strategy,
            "strategy_label": STRATEGY_MAP[strategy]["label"],
            "answer": answer,
            "citations": citations,
            "queries": [question],
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    def ask_stream(self, question, strategy="hybrid_top1"):
        result = self.ask(question, strategy=strategy)
        yield "citations", {
            "mode": result["mode"],
            "strategy": result["strategy"],
            "strategy_label": result["strategy_label"],
            "citations": result["citations"],
            "queries": result["queries"],
        }
        answer = result["answer"]
        step = 3
        for i in range(0, len(answer), step):
            yield "token", {"text": answer[i:i + step]}
        yield "done", result

    def compare(self, question, rag_strategy="hybrid_top1"):
        if rag_strategy == "no_rag":
            rag_strategy = "hybrid_top1"
        return {
            "question": question,
            "no_rag": self.ask(question, strategy="no_rag"),
            "rag": self.ask(question, strategy=rag_strategy),
        }


def build_qa_engine(
    assets_dir=None,
    knowledge_dir=None,
    embedder_dir=None,
    reranker_dir=None,
    llm_url="http://127.0.0.1:8080/v1/chat/completions",
    model="qwen2.5-3b",
    force_demo=False,
):
    """Auto-detect local RAGAssets for LiveRagEngine; fall back cleanly to PreviewQaEngine."""
    if force_demo:
        return PreviewQaEngine()

    assets = Path(assets_dir) if assets_dir else (Path(__file__).resolve().parents[3] / "RAGAssets")
    k_dir = Path(knowledge_dir) if knowledge_dir else None
    if k_dir is None:
        for candidate in (
            assets / "data" / "cmrc2018" / "knowledge" / "full",
            assets / "data" / "cmrc2018" / "knowledge" / "smoke",
        ):
            if candidate.is_dir() and any(candidate.glob("*.txt")):
                k_dir = candidate
                break

    e_dir = (
        Path(embedder_dir)
        if embedder_dir
        else assets / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
    )
    r_dir = (
        Path(reranker_dir)
        if reranker_dir
        else assets / "models" / "reranker" / "bge-reranker-base"
    )

    if k_dir and k_dir.is_dir() and e_dir.is_dir():
        try:
            return LiveRagEngine(
                knowledge_dir=k_dir,
                index_dir=assets / "runtime/e5-cache",
                embedder_dir=e_dir,
                reranker_dir=r_dir if r_dir.is_dir() else None,
                llm_url=llm_url,
                model=model,
            )
        except Exception as exc:
            print(f"[RAGMentor Demo] Live RAG unavailable ({exc}); falling back to preview mode.")
    return PreviewQaEngine()
