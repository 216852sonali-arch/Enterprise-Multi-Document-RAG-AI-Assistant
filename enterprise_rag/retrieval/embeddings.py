"""Embedding back-ends: MiniLM (sentence-transformers) and an offline hash embedder."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Protocol

import numpy as np

from ..config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class _QueryCache:
    def __init__(self, size: int = 512) -> None:
        self.size = size
        self._d: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key: str, value: list[float]) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 (384-d). Free, runs on CPU, ~90 MB download once."""

    def __init__(
        self, model_name: str, batch_size: int = 64, name: str = "minilm", dim: int = 384, max_seq_length: int = 512
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.name = name
        self.dim = dim
        self._model = None
        self._load_lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._cache = _QueryCache()

    def _ensure(self):  # type: ignore[no-untyped-def]
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError as exc:
                        raise RuntimeError(
                            "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                        ) from exc
                    log.info("Loading embedding model %s ...", self.model_name)
                    model = SentenceTransformer(self.model_name, device="cpu")
                    model.max_seq_length = self.max_seq_length
                    self.dim = int(model.get_sentence_embedding_dimension() or 384)
                    self._model = model
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure()
        with self._encode_lock:
            arr = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return arr.astype("float32").tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts) if texts else []

    def embed_query(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self._encode([text])[0]
        self._cache.put(text, vec)
        return vec


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashEmbedder:
    """Deterministic feature-hashing embedder (no model download).

    Much weaker than MiniLM; intended for tests and offline demos only.
    """

    def __init__(self, dim: int = 384) -> None:
        self.name = "hash"
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        toks = _TOKEN.findall(text.lower())
        v = np.zeros(self.dim, dtype="float32")
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        n = float(np.linalg.norm(v))
        if n > 0:
            v /= n
        return v.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class EmbeddingError(RuntimeError):
    pass


class GeminiEmbedder:
    """``gemini-embedding-001`` through the Gemini REST API (free tier available).

    Vectors are re-normalised because truncated (Matryoshka) dimensions are not unit length.
    ``post`` is injectable so the HTTP layer can be tested without a network.
    """

    BATCH = 64

    def __init__(
        self, api_key: str, base_url: str, model: str, dim: int = 768, post: Any = None, sleep: Any = time.sleep
    ) -> None:
        if not api_key:
            raise EmbeddingError("EMBEDDING_BACKEND=gemini needs GEMINI_API_KEY")
        self.api_key, self.base_url, self.model, self.dim = api_key, base_url.rstrip("/"), model, dim
        self.name = f"gemini{dim}"
        self._post = post
        self._sleep = sleep
        self._cache = _QueryCache()

    def _http(self, url: str, body: dict) -> dict:
        post = self._post
        if post is None:
            import httpx

            post = httpx.post
        delay = 1.0
        last = ""
        for attempt in range(4):
            try:
                r = post(url, headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                         json=body, timeout=60)
            except Exception as exc:  # network problem -> retry
                last = str(exc)
            else:
                if r.status_code == 200:
                    return r.json()  # type: ignore[no-any-return]
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in (429, 500, 502, 503, 504):
                    break  # 4xx other than rate limit will not heal by retrying
            if attempt < 3:
                self._sleep(delay)
                delay *= 2
        raise EmbeddingError(f"Gemini embedding request failed: {last}")

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            chunk = texts[i : i + self.BATCH]
            body = {"requests": [
                {"model": f"models/{self.model}", "content": {"parts": [{"text": t[:8000] or " "}]},
                 "taskType": task, "outputDimensionality": self.dim}
                for t in chunk
            ]}
            data = self._http(f"{self.base_url}/models/{self.model}:batchEmbedContents", body)
            embs = data.get("embeddings") or []
            if len(embs) != len(chunk):
                raise EmbeddingError(f"Gemini returned {len(embs)} embeddings for {len(chunk)} inputs")
            for e in embs:
                v = np.asarray(e["values"], dtype="float32")
                n = float(np.linalg.norm(v))
                out.append((v / n if n > 0 else v).tolist())
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT") if texts else []

    def embed_query(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        vec = self._embed([text], "RETRIEVAL_QUERY")[0]
        self._cache.put(text, vec)
        return vec


def make_embedder(settings: Settings) -> Embedder:
    backend = settings.embedding_backend.lower()
    if backend == "auto":
        backend = "gemini" if settings.gemini_api_key else "minilm"
    if backend == "hash":
        log.warning("Using the HASH embedder - retrieval quality is reduced (offline/test mode).")
        return HashEmbedder()
    if backend == "gemini":
        return GeminiEmbedder(
            settings.gemini_api_key, settings.gemini_base_url, settings.gemini_embedding_model, settings.embedding_dim
        )
    if backend in ("bge_m3", "bge-m3"):
        return MiniLMEmbedder(
            "BAAI/bge-m3", max(8, settings.embed_batch_size // 4), name="bgem3", dim=1024, max_seq_length=1024
        )
    return MiniLMEmbedder(settings.embedding_model, settings.embed_batch_size)
