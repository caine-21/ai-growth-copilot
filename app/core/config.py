"""Centralised settings via pydantic-settings.

Values are read from the .env file at the project root (or injected directly
into the process environment). Accessing a missing *required* field raises a
ValidationError at import time — fail-fast behaviour.

Usage:
    from app.core.config import settings
    print(settings.deepseek_api_key)

Why pydantic-settings over os.getenv():
  - Type coercion + validation at startup, not at first use
  - Single source of truth for every env var the app touches
  - .env file loaded automatically; no scattered load_dotenv() calls
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",       # silently ignore unknown env vars in .env
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    # Required — missing value raises ValidationError at startup.
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # ── Database ─────────────────────────────────────────────────────────────
    # Format: postgresql+asyncpg://user:password@host:5432/dbname
    # Empty by default so Layer 1 / Layer 2 (pure WebSocket) runs without DB.
    # Layer 3 will validate non-empty on startup.
    database_url: str = ""

    # ── Deployment environment ────────────────────────────────────────────────
    # Controls startup validation.  "production" enforces Redis for shadow state
    # (required for correctness with >1 worker).  "development" relaxes to
    # InMemoryShadowStateStore so the app runs without Redis in dev/CI.
    environment: str = "development"

    # ── Redis ─────────────────────────────────────────────────────────────────
    # Required in production for cross-worker shadow state (see shadow_state.py).
    # Empty by default so dev runs without Redis.
    redis_url: str = ""

    # ── Shadow Evaluation ────────────────────────────────────────────────────
    # When True, each production run triggers a background V2 shadow run.
    # Can be toggled at runtime via POST /api/shadow/toggle.
    shadow_active: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton.

    Using @lru_cache means the .env file is read exactly once per process.
    In tests, call get_settings.cache_clear() before overriding env vars.
    """
    return Settings()


# Module-level singleton — import and use directly:
#   from app.core.config import settings
settings = get_settings()
