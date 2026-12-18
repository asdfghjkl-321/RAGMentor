"""Local ONNX embedder using the already-verified multilingual-e5-small files.

Mean pooling over the attention mask then L2 normalization, matching the
AnythingLLM native embedder; prefixes 'query: ' / 'passage: ' per model card.
"""

from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np

QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


class E5Embedder:
    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(16, os.cpu_count() or 4)
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    def embed(self, texts, prefix=PASSAGE_PREFIX, batch_size=8, max_length=512):
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = [prefix + text for text in texts[start:start + batch_size]]
            self.tokenizer.enable_truncation(max_length=max_length)
            rows = self.tokenizer.encode_batch(batch)
            encoded = {"input_ids": np.asarray([r.ids for r in rows]),
                       "attention_mask": np.asarray([r.attention_mask for r in rows])}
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

    def index(self, texts, cache_dir):
        """Share a verified ordering of E5 vectors between replay and live demo."""
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(b"e5-mean-passage-512-batch8-v1")
        for path in (self.model_dir / "tokenizer.json", self.model_dir / "onnx/model_quantized.onnx"):
            with path.open("rb") as f:
                for data in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(data)
        for text in texts:
            h.update(text.encode("utf-8") + b"\0")
        dest = cache_dir / (h.hexdigest() + ".npy")
        if dest.is_file():
            result = np.load(dest, allow_pickle=False)
            if result.shape == (len(texts), 384):
                return result
        parts = []
        for offset in range(0, len(texts), 256):
            print("Embedding", offset, "/", len(texts), flush=True)
            parts.append(self.embed(texts[offset:offset + 256]))
        result = np.concatenate(parts)
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as f:
            np.save(f, result, allow_pickle=False)
        Path(f.name).replace(dest)
        return result

    def embed_query(self, text):
        return self.embed([text], prefix=QUERY_PREFIX)[0]
