from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from app.config import EMBEDDING_MODEL_NAME, ONNX_BGE_M3_FILE, ONNX_BGE_M3_REPO
from app.core.errors import VectorDBConnectionError
from app.core.trace import log_trace

_EMBEDDER_CACHE: dict[str, "BgeM3Embedder"] = {}
_EMBEDDER_LOCK = threading.Lock()


class BgeM3Embedder:
    """Thread-safe BGE-M3 query embedder with ONNX Runtime primary and PyTorch fallback."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        onnx_repo: str = ONNX_BGE_M3_REPO,
        onnx_file: str = ONNX_BGE_M3_FILE,
    ) -> None:
        self.model_name = model_name
        self.onnx_repo = onnx_repo
        self.onnx_file = onnx_file
        self._lock = threading.Lock()
        self._session: Any | None = None
        self._tokenizer: Any | None = None
        self._st_model: Any | None = None
        self.backend_name: str | None = None

    @property
    def is_ready(self) -> bool:
        return self._session is not None or self._st_model is not None

    def _download_hf_file(self, repo_id: str, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
        except Exception:
            return hf_hub_download(repo_id=repo_id, filename=filename)

    def _init_onnx(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        candidates = [
            (self.onnx_repo, self.onnx_file),
            ("onnx-community/bge-m3-ONNX", "onnx/model_int8.onnx"),
        ]
        last_exc: Exception | None = None
        for repo_id, model_file in candidates:
            try:
                t0 = time.perf_counter()
                log_trace(
                    "EMBED_LOAD",
                    "AI-API -> ONNX",
                    f"Loading ONNX embedder '{repo_id}' ({model_file})...",
                )
                tok_path = self._download_hf_file(repo_id, "tokenizer.json")
                onnx_path = self._download_hf_file(repo_id, model_file)

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session = ort.InferenceSession(
                    onnx_path,
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                tokenizer = Tokenizer.from_file(tok_path)
                tokenizer.enable_truncation(max_length=512)
                tokenizer.enable_padding(pad_id=1, pad_token="<pad>")

                self._session = session
                self._tokenizer = tokenizer
                self.backend_name = f"onnxruntime:{repo_id}"
                load_ms = (time.perf_counter() - t0) * 1000
                log_trace(
                    "EMBED_RDY",
                    "ONNX -> AI-API",
                    f"Loaded BGE-M3 ONNX model '{repo_id}' in {load_ms:.1f}ms",
                )
                return
            except Exception as exc:
                last_exc = exc
                log_trace(
                    "EMBED_WARN",
                    "ONNX -> AI-API",
                    f"ONNX candidate '{repo_id}' failed: {exc}",
                    level="WARN",
                )
        raise RuntimeError(f"All ONNX BGE-M3 candidates failed: {last_exc}")

    def _init_sentence_transformer(self) -> None:
        from sentence_transformers import SentenceTransformer

        t0 = time.perf_counter()
        log_trace(
            "EMBED_LOAD",
            "AI-API -> ST",
            f"Loading SentenceTransformer '{self.model_name}'...",
        )
        try:
            model = SentenceTransformer(self.model_name, local_files_only=True)
            source = "local HF cache"
        except Exception:
            model = SentenceTransformer(self.model_name)
            source = "HuggingFace hub"
        self._st_model = model
        self.backend_name = "sentence_transformers"
        load_ms = (time.perf_counter() - t0) * 1000
        log_trace(
            "EMBED_RDY",
            "ST -> AI-API",
            f"Loaded '{self.model_name}' from {source} in {load_ms:.1f}ms",
        )

    def _ensure_loaded(self) -> None:
        if self.is_ready:
            return
        with self._lock:
            if self.is_ready:
                return
            errors: list[str] = []
            try:
                self._init_onnx()
                return
            except Exception as exc:
                errors.append(f"onnx={exc}")
            try:
                self._init_sentence_transformer()
                return
            except Exception as exc:
                errors.append(f"sentence_transformers={exc}")
            raise VectorDBConnectionError(
                f"Unable to initialize embedding model '{self.model_name}': {'; '.join(errors)}"
            )

    def warmup(self) -> dict[str, Any]:
        self._ensure_loaded()
        vec = self.embed_query("dimension warmup")
        return {"backend": self.backend_name, "dim": len(vec), "ready": self.is_ready}

    def embed_query(self, text: str) -> list[float]:
        self._ensure_loaded()
        t0 = time.perf_counter()
        if self._session is not None and self._tokenizer is not None:
            encoded = self._tokenizer.encode(text)
            input_ids = np.asarray([encoded.ids], dtype=np.int64)
            attention_mask = np.asarray([encoded.attention_mask], dtype=np.int64)

            feed: dict[str, np.ndarray] = {}
            for inp in self._session.get_inputs():
                if inp.name == "input_ids":
                    feed["input_ids"] = input_ids
                elif inp.name == "attention_mask":
                    feed["attention_mask"] = attention_mask
                elif inp.name == "token_type_ids":
                    feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, feed)
            output_names = [o.name for o in self._session.get_outputs()]
            vec_arr: np.ndarray | None = None
            for idx, name in enumerate(output_names):
                if name in ("sentence_embedding", "dense_vecs") and outputs[idx].ndim == 2:
                    vec_arr = outputs[idx][0]
                    break
            if vec_arr is None:
                primary = outputs[0]
                if primary.ndim == 3:
                    vec_arr = primary[0, 0, :]  # CLS pooling matches BGE-M3 config
                elif primary.ndim == 2:
                    vec_arr = primary[0]
                else:
                    raise VectorDBConnectionError(f"Unexpected ONNX output shape: {primary.shape}")

            vec_arr = np.asarray(vec_arr, dtype=np.float32)
            norm = float(np.linalg.norm(vec_arr))
            if norm > 0.0:
                vec_arr = vec_arr / norm
            vector = vec_arr.tolist()
        elif self._st_model is not None:
            emb = self._st_model.encode(text, normalize_embeddings=True, show_progress_bar=False)
            vector = emb.tolist() if hasattr(emb, "tolist") else list(emb)
        else:
            raise VectorDBConnectionError("No embedding backend initialized.")

        embed_ms = (time.perf_counter() - t0) * 1000
        log_trace(
            "EMBED_VEC",
            "AI-API -> EMBED",
            f"Encoded query via {self.backend_name} -> dim={len(vector)} in {embed_ms:.1f}ms",
        )
        return vector


def get_bge_m3_embedder() -> BgeM3Embedder:
    key = f"{EMBEDDING_MODEL_NAME}|{ONNX_BGE_M3_REPO}|{ONNX_BGE_M3_FILE}"
    cached = _EMBEDDER_CACHE.get(key)
    if cached is not None:
        return cached
    with _EMBEDDER_LOCK:
        cached = _EMBEDDER_CACHE.get(key)
        if cached is not None:
            return cached
        instance = BgeM3Embedder()
        _EMBEDDER_CACHE[key] = instance
        return instance
