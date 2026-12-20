"""Central configuration. Every field can be overridden by an environment
variable with the same name in UPPER_CASE (or via a ``.env`` file)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:  # python-dotenv is optional
        pass


def _coerce(raw: str, default: object) -> object:
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(default, int):
        return int(float(raw))
    if isinstance(default, float):
        return float(raw)
    return raw


@dataclass(frozen=True)
class Settings:
    # ---- storage -------------------------------------------------------
    data_dir: str = "./data"
    vector_backend: str = "chroma"  # chroma (embedded) | chroma_http (server, multi-worker) | memory (tests)
    api_workers: int = 1  # must match uvicorn --workers; >1 requires VECTOR_BACKEND=chroma_http
    chroma_host: str = "localhost"
    chroma_port: int = 8000
    chroma_token: str = ""
    chroma_ssl: bool = False
    stale_processing_seconds: int = 300
    stale_queued_seconds: int = 3600

    # ---- security ------------------------------------------------------
    jwt_secret: str = ""  # auto-generated and persisted when empty
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 120
    allow_registration: bool = True
    admin_username: str = ""  # this username becomes an admin when it registers (the first user always is)
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    rate_limit_per_minute: int = 120
    login_max_failures: int = 5
    login_lockout_seconds: int = 300

    # ---- uploads / ingestion ------------------------------------------
    max_upload_mb: int = 500
    max_pdf_pages: int = 5000
    max_rows_indexed: int = 500_000  # CSV / XLSX rows indexed per file
    chunk_size: int = 1000  # characters
    chunk_overlap: int = 150
    min_chunk_chars: int = 150
    embed_batch_size: int = 64
    ingest_workers: int = 2
    keep_uploads: bool = False
    pdf_ocr_enabled: bool = True  # automatic OCR fallback; silently skipped when Tesseract is missing
    ocr_languages: str = "eng"
    ocr_max_pages: int = 200

    # ---- embeddings / retrieval ---------------------------------------
    embedding_backend: str = "auto"  # auto (gemini if GEMINI_API_KEY else minilm) | minilm | bge_m3 | gemini | hash
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k_vector: int = 20
    top_k_bm25: int = 20
    rerank_candidates: int = 15
    final_k: int = 5
    rrf_k: int = 60
    reranker_enabled: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Cross-encoder logit below which evidence is considered too weak to answer.
    rerank_min_score: float = -5.0

    # ---- LLM (all options are free) -----------------------------------
    llm_provider: str = "gemini"  # auto | ollama | openai_compat | local | extractive
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    openai_base_url: str = "https://api.groq.com/openai/v1"
    openai_api_key: str = ""
    openai_model: str = "llama-3.1-8b-instant"
    local_model: str = "Qwen/Qwen2.5-1.5B-Instruct"  # LLM_PROVIDER=local (runs in-process via transformers)
    llm_timeout_seconds: int = 120
    llm_max_tokens: int = 512
    llm_temperature: float = 0.1
    memory_turns: int = 4  # previous turns fed back to the LLM

    # ---- caching -------------------------------------------------------
    cache_size: int = 256
    cache_ttl_seconds: int = 3600

    # ---- MLflow --------------------------------------------------------
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str = ""  # default: sqlite file inside data_dir
    mlflow_experiment: str = "enterprise-rag"

    log_level: str = "INFO"
    log_json: bool = True  # JSON-lines logs carrying rid=<request id>

    # ---- shared infrastructure (required when API_WORKERS > 1) ----------
    redis_url: str = ""  # e.g. redis://redis:6379/0 ; empty = in-process memory (single worker only)
    ingest_mode: str = "thread"  # thread | queue (arq worker via Redis)
    ingest_max_attempts: int = 3

    # ---- Gemini (generation, embeddings, vision) ------------------------
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-3.8-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768  # gemini-embedding-001 supports 128-3072 (Matryoshka)
    vision_enabled: bool = False  # describe figures / table images with Gemini Vision at ingestion
    vision_max_images: int = 20
    vision_model: str = "gemini-3.8-flash"

    # ---- usage, quotas and cost ----------------------------------------
    quota_daily_tokens: int = 0  # 0 = unlimited
    quota_monthly_tokens: int = 0
    cost_per_1k_input: float = 0.0  # USD per 1k tokens (free tiers: 0)
    cost_per_1k_output: float = 0.0
    audit_retention_days: int = 365

    # ---- parsing / chunking (element aware) -----------------------------
    pdf_layout_parser: str = "auto"  # auto | pymupdf4llm | pypdf
    chunk_min_tokens: int = 400
    chunk_max_tokens: int = 600
    chunk_overlap_ratio: float = 0.15
    table_max_chars: int = 8000
    ocr_min_chars: int = 50
    boilerplate_page_ratio: float = 0.60

    # ---- retrieval / safety --------------------------------------------
    rerank_backend: str = "torch"  # torch | onnx
    verify_groundedness: bool = True
    min_lexical_coverage: float = 0.34  # used when the re-ranker is unavailable: share of question terms found in the evidence
    min_claim_support: float = 0.65  # share of a claim's content words found in the cited passage
    glossary_path: str = ""  # JSON {"ACRONYM": "expansion"}; default: <data_dir>/glossary.json

    # ------------------------------------------------------------------
    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        _load_dotenv()
        values: dict[str, object] = {}
        for f in fields(cls):
            raw = os.getenv(f.name.upper())
            if raw is not None and raw != "":
                values[f.name] = _coerce(raw, f.default)
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

    def with_overrides(self, **kw: object) -> Settings:
        return replace(self, **kw)  # type: ignore[arg-type]

    # ---- derived paths ------------------------------------------------
    @property
    def data_path(self) -> Path:
        return Path(self.data_dir).expanduser().resolve()

    @property
    def upload_path(self) -> Path:
        return self.data_path / "uploads"

    @property
    def chroma_path(self) -> Path:
        return self.data_path / "chroma"

    @property
    def sqlite_path(self) -> Path:
        return self.data_path / "app.db"

    @property
    def resolved_glossary_path(self) -> Path:
        return Path(self.glossary_path) if self.glossary_path else self.data_path / "glossary.json"

    @property
    def tables_path(self) -> Path:
        return self.data_path / "tables.db"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        for p in (self.data_path, self.upload_path, self.chroma_path):
            p.mkdir(parents=True, exist_ok=True)

    def resolved_jwt_secret(self) -> str:
        """Return the configured secret, or create+persist a random one."""
        if self.jwt_secret:
            return self.jwt_secret
        self.ensure_dirs()
        secret_file = self.data_path / ".jwt_secret"
        if secret_file.exists():
            value = secret_file.read_text(encoding="utf-8").strip()
            if value:
                return value
        value = secrets.token_urlsafe(48)
        secret_file.write_text(value, encoding="utf-8")
        try:
            secret_file.chmod(0o600)
        except OSError:
            pass
        return value

    @property
    def resolved_mlflow_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return f"sqlite:///{(self.data_path / 'mlflow.db').as_posix()}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
