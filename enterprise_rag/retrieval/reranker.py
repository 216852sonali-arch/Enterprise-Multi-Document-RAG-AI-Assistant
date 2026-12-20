"""Cross-encoder re-ranker (free, local, ~80 MB)."""

from __future__ import annotations

import logging
import math
import threading

log = logging.getLogger(__name__)


def normalize_scores(scores: list[float]) -> list[float]:
    """Return raw logits regardless of the sentence-transformers version.

    Some versions apply a sigmoid to single-label cross-encoders (scores in 0..1);
    convert those back to logits so ``RERANK_MIN_SCORE`` keeps one meaning.
    """
    if scores and all(0.0 <= s <= 1.0 for s in scores):
        eps = 1e-6
        return [math.log(min(max(s, eps), 1 - eps) / (1 - min(max(s, eps), 1 - eps))) for s in scores]
    return scores


class CrossEncoderReranker:
    def __init__(self, model_name: str, enabled: bool = True, backend: str = "torch") -> None:
        self.backend = backend
        self.active_backend = "torch"
        self.model_name = model_name
        self.enabled = enabled
        self._model = None
        self._failed = False
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.enabled and not self._failed

    def load(self) -> bool:
        """Load the model; on failure disable re-ranking instead of crashing."""
        if not self.active:
            return False
        if self._model is not None:
            return True
        with self._load_lock:
            if self._model is not None:
                return True
            try:
                from sentence_transformers import CrossEncoder

                log.info("Loading re-ranker %s ...", self.model_name)
                if self.backend == "onnx":
                    try:  # ONNX Runtime: ~2-3x faster on CPU (needs `pip install optimum[onnxruntime]`)
                        self._model = CrossEncoder(self.model_name, device="cpu", max_length=384, backend="onnx")
                        self.active_backend = "onnx"
                        return True
                    except Exception as exc:
                        log.warning("ONNX re-ranker unavailable (%s); falling back to PyTorch.", exc)
                self._model = CrossEncoder(self.model_name, device="cpu", max_length=384)
                return True
            except Exception as exc:
                self._failed = True
                log.warning("Re-ranker unavailable (%s). Continuing without re-ranking.", exc)
                return False

    def score(self, query: str, passages: list[str]) -> list[float] | None:
        """Relevance logits for each passage, or ``None`` if unavailable."""
        if not passages or not self.load():
            return None
        try:
            with self._predict_lock:
                scores = self._model.predict(  # type: ignore[union-attr]
                    [(query, p) for p in passages],
                    batch_size=16,
                    show_progress_bar=False,
                )
            return normalize_scores([float(s) for s in scores])
        except Exception as exc:
            log.warning("Re-ranking failed (%s); using fused order.", exc)
            return None


def score_stats(scores: list[float], fused_order: list[int]) -> dict[str, float]:
    """Distribution of re-rank scores + how much the cross-encoder reshuffled the fused order.

    ``fused_order[i]`` is the original (RRF) position of the candidate that the re-ranker
    placed at position ``i``.
    """
    if not scores:
        return {}
    ordered = sorted(scores)
    n = len(ordered)
    return {
        "rerank_min": round(ordered[0], 3),
        "rerank_p50": round(ordered[n // 2], 3),
        "rerank_mean": round(sum(ordered) / n, 3),
        "rerank_max": round(ordered[-1], 3),
        "rank_shift_mean": round(sum(abs(i - orig) for i, orig in enumerate(fused_order)) / n, 3),
        "top1_changed": 1.0 if fused_order and fused_order[0] != 0 else 0.0,
    }
