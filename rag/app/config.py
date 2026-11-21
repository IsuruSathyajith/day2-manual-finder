"""Single source of truth for configuration. Nothing else reads the environment.

Values come from the process environment, falling back to ``rag/.env`` (untracked).
Every model slug lives here so swapping a model is a configuration change only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

RAG_DIR = Path(__file__).resolve().parent.parent
load_dotenv(RAG_DIR / ".env", override=False)


class ConfigError(RuntimeError):
    """A configuration problem (missing key, paid slug, bad backend). Not an upstream failure."""


def _get(name: str, default: str = "") -> str:
    val = os.environ.get(name, default)
    # Watch-out from the brief: stray spaces or quotes around the key / slugs.
    return val.strip().strip('"').strip("'").strip()


def _bool(name: str, default: bool = False) -> bool:
    return _get(name, str(default)).lower() in {"1", "true", "yes", "on"}


def _list(name: str, default: str = "") -> list[str]:
    return [s.strip() for s in _get(name, default).split(",") if s.strip()]


def is_free_slug(slug: str) -> bool:
    return slug.endswith(":free") or slug == "openrouter/free"


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    embed_model: str
    embed_dimensions: int
    embed_images: bool
    embed_batch: int
    vision_model: str
    vision_fallbacks: list[str]
    text_model: str
    figure_model: str
    judge_model: str
    allow_paid_models: bool
    vector_backend: str
    qdrant_url: str
    collection: str
    cors_origins: list[str]
    rpm_limit: int
    daily_call_cap: int
    max_retries: int
    request_timeout: float
    figure_text_mode: str
    figure_parts_terms: bool
    table_text_mode: str
    hybrid_alpha: float
    min_score: float
    ocr_engine: str
    ocr_min_conf: float
    ocr_max_garbled: float
    max_ocr_calls: int
    max_pdf_captions: int
    data_dir: Path = field(default_factory=lambda: RAG_DIR / "data")

    # ---- derived paths -------------------------------------------------
    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def artefact_dir(self) -> Path:
        return self.data_dir / "artefacts"

    @property
    def index_report_path(self) -> Path:
        return self.data_dir / "index_report.json"

    @property
    def model_check_path(self) -> Path:
        return self.data_dir / "model_check.json"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant_local"

    @property
    def memory_index_dir(self) -> Path:
        return self.data_dir / "memory_index"

    def model_roles(self) -> dict[str, str]:
        return {
            "embeddings": self.embed_model,
            "vision": self.vision_model,
            "text": self.text_model,
            "figure": self.figure_model,
            "judge": self.judge_model,
        }

    # ---- checks ---------------------------------------------------------
    def require_key(self) -> str:
        if not self.api_key:
            raise ConfigError(
                "OPENROUTER_API_KEY is not set. Put it in rag/.env (see rag/.env.example) "
                "or export it in your shell. No model call was made."
            )
        if " " in self.api_key or not self.api_key.startswith("sk-or-"):
            raise ConfigError(
                "OPENROUTER_API_KEY looks malformed (expected it to start with 'sk-or-' and contain no spaces)."
            )
        return self.api_key

    def problems(self) -> list[str]:
        """Static configuration problems, without any network call."""
        out: list[str] = []
        if not self.api_key:
            out.append("OPENROUTER_API_KEY missing: add it to rag/.env")
        if not self.allow_paid_models:
            for role, slug in self.model_roles().items():
                if not is_free_slug(slug):
                    out.append(
                        f"{role} model '{slug}' is not a free slug (must end in ':free'). "
                        "Refusing to use it so nothing is ever billed."
                    )
            for slug in self.vision_fallbacks:
                if not is_free_slug(slug):
                    out.append(f"vision fallback '{slug}' is not a free slug")
        if self.vector_backend not in {"qdrant", "qdrant-local", "memory"}:
            out.append(f"VECTOR_BACKEND '{self.vector_backend}' must be qdrant, qdrant-local or memory")
        if self.figure_text_mode not in {"caption", "title_only"}:
            out.append("FIGURE_TEXT_MODE must be caption or title_only")
        if self.table_text_mode not in {"linearised", "raw"}:
            out.append("TABLE_TEXT_MODE must be linearised or raw")
        return out

    def require_free_slug(self, slug: str) -> None:
        if not self.allow_paid_models and not is_free_slug(slug):
            raise ConfigError(
                f"Model '{slug}' is not a free OpenRouter slug. This project only calls ':free' models "
                "(set ALLOW_PAID_MODELS=true to override, which may cost money)."
            )


def load_settings() -> Settings:
    data_dir = Path(_get("DATA_DIR") or (RAG_DIR / "data"))
    if not data_dir.is_absolute():
        data_dir = RAG_DIR / data_dir
    return Settings(
        api_key=_get("OPENROUTER_API_KEY"),
        base_url=_get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        embed_model=_get("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b:free"),
        embed_dimensions=int(_get("EMBED_DIMENSIONS", "1024") or 0),
        embed_images=_bool("EMBED_IMAGES", False),
        embed_batch=int(_get("EMBED_BATCH", "64")),
        vision_model=_get("VISION_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
        vision_fallbacks=_list("VISION_FALLBACKS", "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free"),
        text_model=_get("TEXT_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        figure_model=_get("FIGURE_MODEL", "nvidia/nemotron-3.5-super-vl:free"),
        judge_model=_get("JUDGE_MODEL", "nvidia/nemotron-3.5-lightning:free"),
        allow_paid_models=_bool("ALLOW_PAID_MODELS", False),
        vector_backend=_get("VECTOR_BACKEND", "qdrant-local"),
        qdrant_url=_get("QDRANT_URL", "http://localhost:6333"),
        collection=_get("QDRANT_COLLECTION", "manuals"),
        cors_origins=_list("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"),
        rpm_limit=int(_get("RPM_LIMIT", "18")),
        daily_call_cap=int(_get("DAILY_CALL_CAP", "50")),
        max_retries=int(_get("MAX_RETRIES", "3")),
        request_timeout=float(_get("REQUEST_TIMEOUT", "120")),
        figure_text_mode=_get("FIGURE_TEXT_MODE", "caption"),
        figure_parts_terms=_bool("FIGURE_PARTS_TERMS", False),
        table_text_mode=_get("TABLE_TEXT_MODE", "linearised"),
        hybrid_alpha=float(_get("HYBRID_ALPHA", "0") or 0),
        min_score=float(_get("MIN_SCORE", "0") or 0),
        ocr_engine=_get("OCR_ENGINE", "auto"),
        ocr_min_conf=float(_get("OCR_MIN_CONF", "60")),
        ocr_max_garbled=float(_get("OCR_MAX_GARBLED", "0.35")),
        max_ocr_calls=int(_get("MAX_OCR_CALLS", "5")),
        max_pdf_captions=int(_get("MAX_PDF_CAPTIONS", "0")),
        data_dir=data_dir,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
