"""Runtime settings, read once from environment variables (and a local .env file).

Every limit that protects the free API tiers lives here so it can be tuned in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- credentials -------------------------------------------------------
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    adzuna_app_id: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID", ""))
    adzuna_app_key: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY", ""))

    # --- models ------------------------------------------------------------
    # Reasoning-heavy steps (intake, planning, the brief).
    primary_model: str = field(default_factory=lambda: os.getenv("SCOUT_PRIMARY_MODEL", "openai/gpt-oss-120b"))
    # Used when the primary model fails or returns malformed output.
    fallback_model: str = field(default_factory=lambda: os.getenv("SCOUT_FALLBACK_MODEL", "openai/gpt-oss-20b"))

    # --- Groq free-tier protection -------------------------------------------
    # Groq free tier: 8,000 tokens/minute and 1,000 requests/day per model.
    # We budget below both so a run never trips the limit.
    groq_tokens_per_minute: int = field(default_factory=lambda: _int("SCOUT_GROQ_TPM", 7000))
    groq_daily_request_cap: int = field(default_factory=lambda: _int("SCOUT_GROQ_DAILY_CAP", 400))

    # --- Adzuna free-tier protection -----------------------------------------
    # Adzuna free tier is roughly 25 calls/minute and 250/day; we stay well under.
    adzuna_min_interval_s: float = field(default_factory=lambda: _float("SCOUT_ADZUNA_MIN_INTERVAL", 3.0))
    adzuna_daily_cap: int = field(default_factory=lambda: _int("SCOUT_ADZUNA_DAILY_CAP", 150))
    adzuna_calls_per_run: int = field(default_factory=lambda: _int("SCOUT_ADZUNA_CALLS_PER_RUN", 12))
    adzuna_timeout_s: float = field(default_factory=lambda: _float("SCOUT_ADZUNA_TIMEOUT", 15.0))

    # --- caching -------------------------------------------------------------
    # Identical Adzuna queries within this window are served from disk.
    adzuna_cache_ttl_s: int = field(default_factory=lambda: _int("SCOUT_ADZUNA_CACHE_TTL", 24 * 3600))
    # Cache LLM responses on disk (handy while developing: reruns cost no tokens).
    llm_cache: bool = field(default_factory=lambda: _bool("SCOUT_LLM_CACHE", False))
    # Never call the network for jobs; only answer from the cache.
    offline: bool = field(default_factory=lambda: _bool("SCOUT_OFFLINE", False))

    # --- agent behaviour -----------------------------------------------------
    min_postings: int = field(default_factory=lambda: _int("SCOUT_MIN_POSTINGS", 25))
    # Analysis: postings per LLM batch, the most postings analysed per run, and the models
    # batches are spread across (each model has its own Groq rate limit, so this parallelises).
    batch_size: int = field(default_factory=lambda: _int("SCOUT_BATCH_SIZE", 25))
    max_analysed: int = field(default_factory=lambda: _int("SCOUT_MAX_ANALYSED", 300))
    batch_models: tuple[str, ...] = field(default_factory=lambda: tuple(
        m.strip() for m in os.getenv(
            "SCOUT_BATCH_MODELS", "openai/gpt-oss-20b,qwen/qwen3.8-27b,openai/gpt-oss-120b"
        ).split(",") if m.strip()
    ))
    skill_checks_per_run: int = field(default_factory=lambda: _int("SCOUT_SKILL_CHECKS", 8))
    max_fetch_retries: int = 2  # fixed by the spec: broaden at most twice
    max_clarification_rounds: int = 2

    cache_dir: Path = field(default_factory=lambda: Path(os.getenv("SCOUT_CACHE_DIR", PROJECT_ROOT / ".cache")))


settings = Settings()
