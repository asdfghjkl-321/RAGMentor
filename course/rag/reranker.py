"""Local cross-encoder reranking with quantized bge-reranker-base ONNX."""

from pathlib import Path

import numpy as np


class Reranker:
    def __init__(self, model_dir):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def score(self, query, texts, batch_size=8, max_length=512):
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch), batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="np",
            )
            if "token_type_ids" in self.input_names and "token_type_ids" not in encoded:
                encoded["token_type_ids"] = np.zeros_like(encoded["input_ids"])
            feed = {
                name: encoded[name].astype(np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")
                if name in self.input_names and name in encoded
            }
            logits = self.session.run(None, feed)[0].reshape(-1)
            scores.extend(float(value) for value in logits)
        return scores

    def rerank(self, query, candidates, top_k=4):
        if not candidates:
            return []
        texts = [item["chunk"]["text"] for item in candidates]
        scores = self.score(query, texts)
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        return [
            {**candidates[i], "rerank_score": scores[i]}
            for i in order[:top_k]
        ]
