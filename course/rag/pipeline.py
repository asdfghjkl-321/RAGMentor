"""Configurable RAG pipeline over the frozen CMRC knowledge documents.

Stages (each independently switchable for ablation):
  retrieval: vector | bm25 | hybrid (RRF fusion)
  rewrite:   [] or any of decompose/enrich/diversify/step_back
  rerank:    on/off (local cross-encoder)
Generation always uses the local Qwen2.5-3B with one fixed prompt template.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np

from .bm25 import BM25Index
from .chunking import chunk_document, parse_knowledge_document
from .embedder import E5Embedder
from .fusion import VectorIndex, rrf_fuse
from .reranker import Reranker
from .rewrite import expand_queries
from .selector import select_adaptive_candidates

GENERATION_PROMPT = (
    "你是中文百科资料问答助手。仅根据提供的上下文回答，不要使用外部知识。"
    "只输出简短答案，不复述问题；资料不足时回答：知识库中没有足够资料。\n"
    "上下文：\n{context}\n\n问题：{question}"
)
NO_CONTEXT_ANSWER = "知识库中没有足够资料。"
NO_RAG_PROMPT = (
    "你是中文百科问答助手。请直接简短回答，不复述问题；"
    "不知道时回答：知识库中没有足够资料。\n问题：{question}"
)
LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen2.5-3b"


@dataclass
class PipelineConfig:
    retrieval: str = "hybrid"
    rewrite_modes: list = field(default_factory=list)
    rerank: bool = False
    top_k: int = 4
    candidates: int = 12
    chunk_size: int = 400
    overlap: int = 80
    max_tokens: int = 64
    temperature: float = 0.1
    context_score_ratio: float = None

    # Adaptive candidate budget: gap threshold for Top1/Top4 selection (0 disables).
    adaptive_gap_delta: float = 0.0

    def signature(self):
        fields = {key: value for key, value in vars(self).items()
                  if not (key == "context_score_ratio" and value is None)
                  and not (key == "adaptive_gap_delta" and value == 0.0)}
        return hashlib.sha256(
            json.dumps(fields, sort_keys=True).encode()
        ).hexdigest()[:16]


def _generate(prompt, max_tokens, temperature, timeout=180):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    request = urllib.request.Request(
        LLM_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"]


class RagPipeline:
    def __init__(self, knowledge_dir, embedder_dir, reranker_dir=None, config=None,
                 embedding_cache=None, index_dir=None):
        self.config = config or PipelineConfig()
        documents = [
            parse_knowledge_document(path.read_text(encoding="utf-8"))
            for path in sorted(Path(knowledge_dir).glob("*.txt"))
        ]
        self.chunks = []
        for document in documents:
            self.chunks.extend(
                chunk_document(document, self.config.chunk_size, self.config.overlap)
            )
        self.bm25 = BM25Index(self.chunks)
        self.embedder = E5Embedder(embedder_dir)
        if index_dir:
            matrix = self.embedder.index([chunk["text"] for chunk in self.chunks], index_dir)
        elif embedding_cache and embedding_cache.is_file():
            matrix = np.load(embedding_cache, allow_pickle=False)
        else:
            matrix = self.embedder.embed([chunk["text"] for chunk in self.chunks])
            if embedding_cache:
                temporary = embedding_cache.with_suffix(".tmp")
                with temporary.open("wb") as output:
                    np.save(output, matrix, allow_pickle=False)
                temporary.replace(embedding_cache)
        self.vector = VectorIndex(self.chunks, matrix)
        self.reranker = Reranker(reranker_dir) if reranker_dir else None

    def retrieve(self, question, source_ids=None, config=None):
        config = config or self.config
        if config.context_score_ratio is not None and config.adaptive_gap_delta > 0:
            raise ValueError("Choose either RRF context filtering or adaptive vector gap selection")
        queries = (
            expand_queries(question, config.rewrite_modes)
            if config.rewrite_modes else [question]
        )
        rankings = []
        for query in queries:
            if config.retrieval in ("bm25", "hybrid"):
                rankings.append([
                    hit["chunk"] for hit in
                    self.bm25.search(query, config.candidates, source_ids)
                ])
            if config.retrieval in ("vector", "hybrid"):
                vector = self.embedder.embed_query(query)
                vector_hits = self.vector.search(vector, config.candidates, source_ids)
                rankings.append([
                    {"chunk_id": hit["chunk"]["chunk_id"],
                     "vector_score": hit.get("score", 0.0),
                     "chunk": hit["chunk"],
                     }
                    for hit in vector_hits
                ])
        fused = rrf_fuse(rankings, top_k=config.candidates)
        if config.rerank:
            if self.reranker is None:
                raise RuntimeError("Rerank enabled but no reranker model loaded")
            selected = self.reranker.rerank(question, fused, config.top_k)
        else:
            selected = fused[:config.top_k]
        if config.context_score_ratio is not None and selected:
            # P6 PR #3 baseline: same ranked candidates as Top4; keep a prefix.
            cutoff = selected[0]["rrf_score"] * config.context_score_ratio
            selected = [item for item in selected if item["rrf_score"] >= cutoff]
        # A BM25-only candidate has no top-12 vector score. Compute its
        # actual cosine instead of treating a missing score as zero.
        if config.adaptive_gap_delta > 0:
            if config.retrieval != "hybrid" or config.rewrite_modes or config.rerank or config.top_k != 4:
                raise ValueError("Calibrated E5 gap requires plain hybrid Top4")
            for item in selected:
                idx = self.vector.positions[item["chunk"]["chunk_id"]]
                item["vector_score"] = float(self.vector.matrix[idx] @ vector)
        vector_scores = [entry.get("vector_score", 0.0) for entry in selected]
        if config.adaptive_gap_delta > 0:
            selected, vector_scores, *_ = select_adaptive_candidates(
                selected, vector_scores, config.top_k, config.adaptive_gap_delta
            )
        return {"queries": queries, "selected": selected, "vector_scores": vector_scores}

    def answer(self, question, source_ids=None):
        started = time.perf_counter()
        retrieval = self.retrieve(question, source_ids)
        context = "\n\n".join(
            "[{}] {}".format(item["chunk"]["source_id"], item["chunk"]["text"])
            for item in retrieval["selected"]
        )
        context = context or "（无检索结果）"
        prompt = GENERATION_PROMPT.format(context=context, question=question)
        answer = _generate(prompt, self.config.max_tokens, self.config.temperature)
        return {
            "answer": answer.strip(),
            "raw_answer": answer,
            "context": context,
            "retrieved_source_ids": list(dict.fromkeys(
                item["chunk"]["source_id"] for item in retrieval["selected"]
            )),
            "retrieved_chunk_ids": [item["chunk"]["chunk_id"] for item in retrieval["selected"]],
            "queries": retrieval["queries"],
            "vector_scores": retrieval.get("vector_scores", []),
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    def answer_without_rag(self, question):
        started = time.perf_counter()
        prompt = NO_RAG_PROMPT.format(question=question)
        answer = _generate(prompt, self.config.max_tokens, self.config.temperature)
        return {
            "answer": answer.strip(),
            "raw_answer": answer,
            "context": "",
            "retrieved_source_ids": [],
            "retrieved_chunk_ids": [],
            "latency_seconds": round(time.perf_counter() - started, 3),
        }
