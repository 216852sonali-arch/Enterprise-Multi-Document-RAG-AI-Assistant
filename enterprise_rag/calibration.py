"""Pick the 'not found' relevance threshold from labelled examples."""

from __future__ import annotations


def best_threshold(answerable: list[float], unanswerable: list[float]) -> tuple[float, dict[str, float]]:
    """Return the threshold maximising balanced accuracy of ``score >= t`` => "answer".

    ``answerable``: top re-rank score of questions the documents can answer.
    ``unanswerable``: top re-rank score of questions they cannot.
    Ties favour the *lower* threshold (answering is preferable to refusing).
    """
    if not answerable or not unanswerable:
        raise ValueError("need at least one answerable and one unanswerable example")
    scores = sorted(set(answerable) | set(unanswerable))
    candidates = [scores[0] - 1.0] + [(a + b) / 2 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1.0]
    best, best_bal, best_stats = candidates[0], -1.0, {}
    for t in candidates:
        tpr = sum(s >= t for s in answerable) / len(answerable)
        tnr = sum(s < t for s in unanswerable) / len(unanswerable)
        bal = (tpr + tnr) / 2
        if bal > best_bal + 1e-12:
            best, best_bal, best_stats = t, bal, {"answer_rate": tpr, "refusal_rate": tnr, "balanced_accuracy": bal}
    return round(best, 2), best_stats


class ThresholdProvider:
    """``RERANK_MIN_SCORE`` per collection: stored in the Chroma collection metadata by
    ``scripts/calibrate.py``; falls back to the ``.env`` default when nothing was calibrated."""

    def __init__(self, store, default: float, ttl: float = 60.0) -> None:  # type: ignore[no-untyped-def]
        import threading

        self.store, self.default, self.ttl = store, default, ttl
        self._cached: tuple[float, float] | None = None
        self._lock = threading.Lock()

    def get(self) -> float:
        import time

        with self._lock:
            if self._cached and time.monotonic() - self._cached[0] < self.ttl:
                return self._cached[1]
        try:
            value = float(self.store.get_calibration().get("rerank_min_score", self.default))
        except Exception:
            value = self.default
        with self._lock:
            self._cached = (time.monotonic(), value)
        return value

    def describe(self) -> dict:
        try:
            return dict(self.store.get_calibration())
        except Exception:
            return {}

    def set(self, value: float, stats: dict | None = None) -> bool:
        import time

        data = {"rerank_min_score": float(value), "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **(stats or {})}
        ok = bool(self.store.set_calibration(data))
        with self._lock:
            self._cached = None
        return ok
