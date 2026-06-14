"""Mutable runtime state — flags that can change without process restart.

Settings in config.py are frozen at startup (cached singleton).  Use this
module for feature flags that operators toggle via API at runtime.

Shadow flag
-----------
The flag lives in a ShadowStateStore, not a bare module global.  With a
bare global each worker in a multi-worker deployment holds its own copy;
a toggle on worker A is invisible to B, C, D.  The Redis-backed store
puts a single key in a shared cache so every worker reads and writes the
same value.

Store selection
  environment=production, redis_url set  → RedisShadowStateStore
  environment=production, redis_url empty → RuntimeError at startup (fail fast)
  environment=development, redis_url set  → RedisShadowStateStore
  environment=development, redis_url empty → InMemoryShadowStateStore
"""

from app.core.config import settings
from app.shadow_state import InMemoryShadowStateStore, RedisShadowStateStore


def _make_shadow_store():
    if settings.environment == "production" and not settings.redis_url:
        raise RuntimeError(
            "REDIS_URL must be set in production so all workers share shadow "
            "state.  Set the REDIS_URL environment variable, or set "
            "ENVIRONMENT=development to allow in-memory fallback."
        )
    if settings.redis_url:
        return RedisShadowStateStore(settings.redis_url, initial=settings.shadow_active)
    return InMemoryShadowStateStore(initial=settings.shadow_active)


_store = _make_shadow_store()


async def shadow_active() -> bool:
    return await _store.get_active()


async def set_shadow_active(value: bool) -> None:
    await _store.set_active(value)


async def toggle_shadow_active() -> bool:
    """Atomically flip and return the new value (delegates to store.toggle())."""
    return await _store.toggle()
