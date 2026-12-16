"""Lightweight CPU ONNX Runtime embedder (Multilingual-E5-small) with BoW fallback for isolated tests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import E5_MODEL_DIR

try:
    import onnxruntime as ort
    from tokenizers import Tokenizer

    _HAS_ORT = True
except Exception:
    ort = None  # type: ignore[assignment]
    Tokenizer = None  # type: ignore[assignment]
    _HAS_ORT = False

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a_arr = np.asarray(a, dtype=np.float32).reshape(-1)
    b_arr = np.asarray(b, dtype=np.float32).reshape(-1)
    if a_arr.size == 0 or b_arr.size == 0 or a_arr.size != b_arr.size:
        return 0.0
    denom = float(np.linalg.norm(a_arr) * np.linalg.norm(b_arr))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denom)


def _resolve_onnx_path(model_dir: Path) -> Path | None:
    if not model_dir.exists():
        return None
    preferred = model_dir / "model.onnx"
    if preferred.exists():
        return preferred
    candidates = sorted(model_dir.glob("*.onnx"))
    return candidates[0] if candidates else None


def _create_ort_session(onnx_path: Path, num_threads: int = 0):
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(num_threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _configure_tokenizer(model_dir: Path, max_length: int = 512):
    tok_path = model_dir / "tokenizer.json"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
    tokenizer = Tokenizer.from_file(str(tok_path))

    pad_token: str | None = None
    pad_id: int | None = None

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            raw_pad = tok_cfg.get("pad_token")
            if isinstance(raw_pad, dict):
                pad_token = raw_pad.get("content")
            elif isinstance(raw_pad, str):
                pad_token = raw_pad
            if pad_token is not None:
                pad_id = tokenizer.token_to_id(pad_token)
        except Exception:
            pass

    cfg_path = model_dir / "config.json"
    if pad_id is None and cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_pad_id = cfg.get("pad_token_id")
            if isinstance(cfg_pad_id, int):
                pad_id = cfg_pad_id
                pad_token = tokenizer.id_to_token(pad_id) or "<pad>"
        except Exception:
            pass

    if pad_id is None:
        for candidate in ("<pad>", "[PAD]", "<|endoftext|>"):
            cid = tokenizer.token_to_id(candidate)
            if cid is not None:
                pad_token = candidate
                pad_id = cid
                break

    if pad_id is None:
        pad_id = 1
        pad_token = "<pad>"

    tokenizer.enable_truncation(max_length=max_length, strategy="longest_first")
    tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token or "<pad>")
    return tokenizer


class OnnxE5Embedder:
    """Fast CPU ONNX embedder for multilingual-e5-small (384-dim, L2-normalized).

    Falls back to a deterministic hashed bag-of-words + bigram encoder ONLY when the
    ONNX model directory is absent (e.g., isolated unit tests).
    """

    def __init__(
        self,
        model_dir: Path | str = E5_MODEL_DIR,
        max_length: int = 256,
        num_threads: int = 0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.dim = 384
        self.is_onnx = False
        self.model_name = "fallback-bow-384"
        self.onnx_path: Path | None = None
        self.tokenizer = None
        self.session = None
        self.input_names: list[str] = []

        onnx_path = _resolve_onnx_path(self.model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        if _HAS_ORT and onnx_path is not None and tok_path.exists():
            try:
                self.onnx_path = onnx_path
                self.tokenizer = _configure_tokenizer(self.model_dir, max_length=max_length)
                self.session = _create_ort_session(onnx_path, num_threads=num_threads)
                self.input_names = [inp.name for inp in self.session.get_inputs()]
                self.model_name = self.model_dir.name
                self.is_onnx = True

                cfg_path = self.model_dir / "config.json"
                if cfg_path.exists():
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(cfg.get("hidden_size"), int):
                        self.dim = int(cfg["hidden_size"])
            except Exception:
                self.is_onnx = False
                self.session = None
                self.tokenizer = None

    def _encode_fallback(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        mat = np.zeros((n, self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            features = list(tokens)
            if len(tokens) >= 2:
                features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                mat[row, idx] += sign
            norm = float(np.linalg.norm(mat[row]))
            if norm > 1e-12:
                mat[row] /= norm
        return mat

    def _encode_prefixed(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        if not self.is_onnx or self.session is None or self.tokenizer is None:
            return self._encode_fallback(texts)

        out_chunks: list[np.ndarray] = []
        for start in range(0, n, batch_size):
            batch_texts = list(texts[start : start + batch_size])
            encodings = self.tokenizer.encode_batch(batch_texts)
            input_ids = np.asarray([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.asarray([e.attention_mask for e in encodings], dtype=np.int64)

            feed: dict[str, np.ndarray] = {}
            if "input_ids" in self.input_names:
                feed["input_ids"] = input_ids
            if "attention_mask" in self.input_names:
                feed["attention_mask"] = attention_mask
            if "token_type_ids" in self.input_names:
                feed["token_type_ids"] = np.asarray([e.type_ids for e in encodings], dtype=np.int64)

            outputs = self.session.run(None, feed)
            hidden = np.asarray(outputs[0], dtype=np.float32)

            if hidden.ndim == 3:
                mask_f = attention_mask[:, :, None].astype(np.float32)
                summed = np.sum(hidden * mask_f, axis=1)
                denom = np.clip(np.sum(mask_f, axis=1), a_min=1e-9, a_max=None)
                pooled = summed / denom
            elif hidden.ndim == 2:
                pooled = hidden
            else:
                raise ValueError(f"Unexpected E5 ONNX output shape: {hidden.shape}")

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
            out_chunks.append(normalized.astype(np.float32, copy=False))

        embs = np.vstack(out_chunks)
        self.dim = int(embs.shape[1])
        return np.ascontiguousarray(embs, dtype=np.float32)

    def encode_passages(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode passages using E5 'passage: ' prefix."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.is_onnx:
            return self._encode_fallback(texts)
        prefixed = [f"passage: {t}" for t in texts]
        return self._encode_prefixed(prefixed, batch_size=batch_size)

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Encode queries using E5 'query: ' prefix."""
        if not queries:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not self.is_onnx:
            return self._encode_fallback(queries)
        prefixed = [f"query: {q.strip()}" for q in queries]
        return self._encode_prefixed(prefixed, batch_size=batch_size)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a 1D L2-normalized float32 vector."""
        return self.encode_queries([query], batch_size=1)[0]

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return cosine_similarity(a, b)
