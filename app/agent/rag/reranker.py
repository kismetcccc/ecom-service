"""Lazy, shared CrossEncoder with bounded batches and explicit failure semantics."""

from dataclasses import replace
from functools import lru_cache
import logging
import math
from pathlib import Path
import threading
import time

from app.agent.rag.backends.base import RetrievedChunk

_logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 8,
                 max_length: int = 512, local_files_only: bool = False):
        self.model_name, self.device = model_name, device
        self.batch_size, self.max_length = batch_size, max_length
        self.local_files_only = local_files_only
        self._model = None
        self._lock = threading.Lock()
        self._retry_at = 0.0
        self._warmup_thread = None

    def _load_model(self, name, *, local_files_only):
        from sentence_transformers import CrossEncoder
        return CrossEncoder(name, device=self.device, max_length=self.max_length,
                            local_files_only=local_files_only, trust_remote_code=False)

    def start_local_warmup(self):
        """Start once. A request arriving during preload can still use RRF."""
        with self._lock:
            if self._model is None and self._warmup_thread is None:
                self._warmup_thread = threading.Thread(
                    target=self._warm_local_model, name="rag-reranker-warmup", daemon=True,
                )
                self._warmup_thread.start()
            return self._warmup_thread

    def _warm_local_model(self):
        started = time.monotonic()
        try:
            model_path = self.model_name
            if not Path(model_path).is_dir():
                from huggingface_hub import snapshot_download
                model_path = snapshot_download(model_path, local_files_only=True)
            model = self._load_model(model_path, local_files_only=True)
            model.predict([("退款", "退换货政策")], batch_size=1, show_progress_bar=False)
            with self._lock:
                self._model = model
            _logger.info("rag_reranker_warmup ready elapsed_ms=%d",
                         (time.monotonic() - started) * 1000)
        except Exception as error:
            # Retain the configured on-demand loading/fallback policy after cooldown.
            with self._lock:
                self._retry_at = time.monotonic() + 60
            _logger.warning("rag_reranker_warmup unavailable type=%s", type(error).__name__)

    def rerank(self, query: str, hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not hits:
            return []
        with self._lock:
            if self._model is None and self._warmup_thread and self._warmup_thread.is_alive():
                raise RuntimeError("Cross-encoder 正在预热")
            if time.monotonic() < self._retry_at:
                raise RuntimeError("Cross-encoder 暂不可用，处于重试冷却期")
            try:
                if self._model is None:
                    self._model = self._load_model(self.model_name, local_files_only=self.local_files_only)
                # Explicit sigmoid makes score semantics consistent across model configs.
                from torch import nn
                scores = self._model.predict(
                    [(query, f"{h.chunk.doc}\n{h.chunk.section}\n{h.chunk.text}") for h in hits],
                    batch_size=self.batch_size, show_progress_bar=False,
                    activation_fn=nn.Sigmoid(), convert_to_numpy=True,
                )
                if len(scores) != len(hits):
                    raise ValueError("Cross-encoder 返回的分数数量不匹配")
                values = [float(score) for score in scores]
                if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
                    raise ValueError("Cross-encoder 必须返回有限的单标签相关性分数")
            except Exception:
                self._retry_at = time.monotonic() + 60
                raise
        ranked = [replace(hit, score=value, score_type="cross_encoder",
                          rerank_score=value, rerank_status="ok")
                  for hit, value in zip(hits, values)]
        return sorted(ranked, key=lambda h: (-h.score, -(h.rrf_score or 0), h.chunk.chunk_id))


@lru_cache(maxsize=4)
def get_reranker(model_name: str, device: str, batch_size: int, max_length: int,
                 local_files_only: bool) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name, device, batch_size, max_length, local_files_only)
