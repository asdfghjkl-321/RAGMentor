"""Local ONNX embedder using the already-verified multilingual-e5-small files.

Mean pooling over the attention mask then L2 normalization, matching the
AnythingLLM native embedder; prefixes 'query: ' / 'passage: ' per model card.
"""

from pathlib import Path

import numpy as np

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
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

    def embed(self, texts, prefix=PASSAGE_PREFIX, batch_size=8, max_length=512):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + text for text in texts[start:start + batch_size]]
            encoded = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="np",
            )
            if "token_type_ids" in self.input_names and "token_type_ids" not in encoded:
                encoded["token_type_ids"] = np.zeros_like(encoded["input_ids"])
            feed = {
                name: encoded[name].astype(np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")
                if name in self.input_names and name in encoded
            }
            output = self.session.run(None, feed)[0]
            mask = encoded["attention_mask"][..., None].astype(np.float32)
            pooled = (output * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            vectors.append(pooled / norms)
        if not vectors:
            return np.zeros((0, 384), dtype=np.float32)
        return np.concatenate(vectors, axis=0).astype(np.float32)

    def embed_query(self, text):
        return self.embed([text], prefix=QUERY_PREFIX)[0]
