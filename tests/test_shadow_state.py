"""Shadow state store tests — protocol invariants and cross-process isolation.

What these tests verify
-----------------------
1. Both store implementations satisfy ShadowStateStore Protocol.
2. InMemoryShadowStateStore: two instances are independent (demonstrates the
   per-worker isolation bug that motivated the Redis store).
3. RedisShadowStateStore: two instances backed by separate client objects but
   sharing the same key-value data share state — models two workers with
   independent connection pools pointing at the same Redis server.
4. RedisShadowStateStore: key not yet seeded — first get returns initial value
   and seeds the key.
5. RedisShadowStateStore: toggle() is atomic — Lua script flip visible across
   two separate client objects.
6. RedisShadowStateStore: Redis errors on get / set / toggle degrade gracefully.
7. app/state.py: production startup without REDIS_URL raises RuntimeError.

Tests inject fake Redis clients — no Redis server required.

--- Point 4 detail ---
test_redis_two_instances_share_state uses:

    shared_data: dict = {}
    fake1 = _FakeRedis(shared_data)   # separate object
    fake2 = _FakeRedis(shared_data)   # separate object

These are TWO DISTINCT Python objects, each holding a reference to the same
dict.  This correctly models production: each worker has its own Redis
connection pool (fake1, fake2) but both point at the same Redis server
(the shared dict).  If the test used a single shared client object
`fake = _FakeRedis(); store1(_client=fake); store2(_client=fake)`, it would
pass but would not model the two-workers scenario.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.shadow_state import (
    ShadowStateStore,
    InMemoryShadowStateStore,
    RedisShadowStateStore,
)


# ── fake Redis helpers ─────────────────────────────────────────────────────────

class _FakeRedis:
    """Minimal fake Redis client.

    Two instances sharing the same `data` dict model two workers with
    independent connection pools (fake1, fake2) pointing at the same
    Redis server (shared_data).  This is the correct production analogy.
    """

    def __init__(self, data: dict | None = None) -> None:
        self._data = data if data is not None else {}

    async def get(self, key: str):
        return self._data.get(key)

    async def set(self, key: str, value: str):
        self._data[key] = value

    async def eval(self, script: str, numkeys: int, *keys_and_args):
        """Simulates the atomic toggle Lua script.

        keys_and_args layout mirrors redis-py: KEYS first, then ARGV.
        keys_and_args[0] = KEYS[1] (the Redis key)
        keys_and_args[1] = ARGV[1] (the initial/fallback value — "0" or "1")

        Mirrors the Lua logic: if key is missing use ARGV[1] as effective
        current value, then flip.  This correctly handles the initial=True case
        where a missing key should be treated as True before flipping to False.
        """
        key     = keys_and_args[0]
        initial = keys_and_args[1] if len(keys_and_args) > 1 else "0"
        current = self._data.get(key)
        effective = current if current is not None else initial
        new_val = "0" if effective == "1" else "1"
        self._data[key] = new_val
        return new_val


class _BrokenRedis:
    """Redis client that always raises — tests degraded-mode behavior."""

    async def get(self, key: str):
        raise ConnectionError("redis: connection refused")

    async def set(self, key: str, value: str):
        raise ConnectionError("redis: connection refused")

    async def eval(self, script: str, numkeys: int, *keys_and_args):
        raise ConnectionError("redis: connection refused")


def _run(coro):
    return asyncio.run(coro)


# ── Protocol compliance ───────────────────────────────────────────────────────

def test_inmemory_satisfies_protocol():
    assert isinstance(InMemoryShadowStateStore(), ShadowStateStore)


def test_redis_satisfies_protocol():
    store = RedisShadowStateStore("redis://unused", _client=_FakeRedis())
    assert isinstance(store, ShadowStateStore)


# ── InMemoryShadowStateStore ──────────────────────────────────────────────────

def test_inmemory_default_is_false():
    assert _run(InMemoryShadowStateStore().get_active()) is False


def test_inmemory_respects_initial_true():
    assert _run(InMemoryShadowStateStore(initial=True).get_active()) is True


def test_inmemory_set_get_roundtrip():
    store = InMemoryShadowStateStore()
    _run(store.set_active(True))
    assert _run(store.get_active()) is True
    _run(store.set_active(False))
    assert _run(store.get_active()) is False


def test_inmemory_toggle_false_to_true():
    store = InMemoryShadowStateStore(initial=False)
    result = _run(store.toggle())
    assert result is True
    assert _run(store.get_active()) is True


def test_inmemory_toggle_true_to_false():
    store = InMemoryShadowStateStore(initial=True)
    result = _run(store.toggle())
    assert result is False
    assert _run(store.get_active()) is False


def test_inmemory_two_instances_are_independent():
    """Demonstrates the per-worker isolation bug — the reason we need Redis.

    Two InMemoryShadowStateStore instances do NOT share state.  In a
    multi-worker deployment each worker has its own instance, so a toggle on
    worker A (store1) is invisible to worker B (store2).
    """
    store1 = InMemoryShadowStateStore()
    store2 = InMemoryShadowStateStore()

    async def run():
        await store1.set_active(True)
        return await store2.get_active()

    shared = _run(run())
    assert shared is False, (
        "InMemoryShadowStateStore instances are independent — "
        "this is the per-worker bug that RedisShadowStateStore fixes"
    )


# ── RedisShadowStateStore ─────────────────────────────────────────────────────

def test_redis_default_is_false():
    store = RedisShadowStateStore("redis://unused", _client=_FakeRedis())
    assert _run(store.get_active()) is False


def test_redis_respects_initial_true():
    store = RedisShadowStateStore("redis://unused", initial=True, _client=_FakeRedis())
    assert _run(store.get_active()) is True


def test_redis_set_get_roundtrip():
    store = RedisShadowStateStore("redis://unused", _client=_FakeRedis())
    _run(store.set_active(True))
    assert _run(store.get_active()) is True
    _run(store.set_active(False))
    assert _run(store.get_active()) is False


def test_redis_two_instances_share_state():
    """The cross-worker invariant: set on one client is visible from another.

    fake1 and fake2 are two DISTINCT _FakeRedis objects — not the same object.
    They share `shared_data`, which models two workers with separate connection
    pools (fake1, fake2) pointing at the same Redis server (shared_data).
    This is the guarantee that InMemoryShadowStateStore cannot provide.
    """
    shared_data: dict = {}
    fake1 = _FakeRedis(shared_data)   # worker A's connection pool
    fake2 = _FakeRedis(shared_data)   # worker B's connection pool

    store1 = RedisShadowStateStore("redis://unused", _client=fake1)
    store2 = RedisShadowStateStore("redis://unused", _client=fake2)

    async def run():
        await store1.set_active(True)
        return await store2.get_active()

    assert _run(run()) is True, (
        "set via store1 (worker A client) must be visible via store2 (worker B client)"
    )

    async def run_off():
        await store1.set_active(False)
        return await store2.get_active()

    assert _run(run_off()) is False


def test_redis_first_get_seeds_key_from_initial():
    """On first get (key absent), the store seeds the Redis key from initial."""
    data: dict = {}
    store = RedisShadowStateStore("redis://unused", initial=True, _client=_FakeRedis(data))
    assert _run(store.get_active()) is True
    assert data.get(RedisShadowStateStore.KEY) == "1"


def test_redis_toggle_false_to_true():
    store = RedisShadowStateStore("redis://unused", _client=_FakeRedis())
    _run(store.set_active(False))
    result = _run(store.toggle())
    assert result is True
    assert _run(store.get_active()) is True


def test_redis_toggle_true_to_false():
    data = {RedisShadowStateStore.KEY: "1"}
    store = RedisShadowStateStore("redis://unused", _client=_FakeRedis(data))
    result = _run(store.toggle())
    assert result is False
    assert _run(store.get_active()) is False


def test_redis_toggle_atomic_across_instances():
    """toggle() result on store1 is immediately visible via store2.get_active().

    Two distinct client objects (separate connection pools, same server) —
    this verifies the atomic flip propagates across worker boundaries.
    """
    shared_data: dict = {}
    store1 = RedisShadowStateStore("redis://unused", _client=_FakeRedis(shared_data))
    store2 = RedisShadowStateStore("redis://unused", _client=_FakeRedis(shared_data))

    async def run():
        await store1.set_active(False)       # start: False
        new = await store1.toggle()          # flip: True
        visible = await store2.get_active()  # worker B reads
        return new, visible

    new, visible = _run(run())
    assert new is True
    assert visible is True, "toggle result on store1 must be visible via store2"


def test_redis_get_error_degrades_to_initial():
    """A Redis error on get must not propagate — returns initial value."""
    store = RedisShadowStateStore("redis://unused", initial=False, _client=_BrokenRedis())
    result = _run(store.get_active())
    assert result is False


def test_redis_set_error_degrades_gracefully():
    """A Redis error on set must not propagate."""
    store = RedisShadowStateStore("redis://unused", _client=_BrokenRedis())
    _run(store.set_active(True))  # must not raise


def test_redis_toggle_error_degrades_to_initial():
    """A Redis error on toggle must not propagate — returns initial value."""
    store = RedisShadowStateStore("redis://unused", initial=False, _client=_BrokenRedis())
    result = _run(store.toggle())
    assert result is False


# ── app/state.py startup guard ────────────────────────────────────────────────

def test_production_without_redis_raises():
    """_make_shadow_store() must raise RuntimeError in production without REDIS_URL.

    This is the fail-fast guard that prevents silent InMemory fallback in
    multi-worker production deployments where in-memory state is incorrect.
    """
    from unittest.mock import patch, MagicMock
    from app.state import _make_shadow_store

    mock = MagicMock()
    mock.environment = "production"
    mock.redis_url = ""
    mock.shadow_active = False

    with patch("app.state.settings", mock):
        with pytest.raises(RuntimeError, match="REDIS_URL"):
            _make_shadow_store()


def test_development_without_redis_uses_inmemory():
    """In development mode, empty REDIS_URL falls back to InMemoryShadowStateStore."""
    from unittest.mock import patch, MagicMock
    from app.state import _make_shadow_store

    mock = MagicMock()
    mock.environment = "development"
    mock.redis_url = ""
    mock.shadow_active = False

    with patch("app.state.settings", mock):
        store = _make_shadow_store()
    assert isinstance(store, InMemoryShadowStateStore)


def test_production_with_redis_uses_redis_store():
    """In production mode with REDIS_URL set, RedisShadowStateStore is selected."""
    from unittest.mock import patch, MagicMock
    from app.state import _make_shadow_store

    mock = MagicMock()
    mock.environment = "production"
    mock.redis_url = "redis://redis-host:6379/0"
    mock.shadow_active = False

    with patch("app.state.settings", mock):
        store = _make_shadow_store()
    assert isinstance(store, RedisShadowStateStore)


def test_module_startup_fails_in_production_without_redis():
    """The RuntimeError fires at the module-level import, not just in the helper.

    test_production_without_redis_raises calls _make_shadow_store() directly.
    That does NOT prove the module-level `_store = _make_shadow_store()` line
    fails during import — only that the helper raises when called manually.

    This test patches app.core.config.settings (the source that state.py imports
    from) so that when importlib.reload(state_module) re-runs
    `from app.core.config import settings`, it picks up the production mock and
    hits the RuntimeError on the module-level assignment, not in a helper call.
    """
    import importlib
    import app.state as state_module
    from unittest.mock import patch, MagicMock

    mock = MagicMock()
    mock.environment = "production"
    mock.redis_url = ""
    mock.shadow_active = False

    try:
        # Patch the source module so the reload re-binds `settings` to `mock`
        with patch("app.core.config.settings", mock):
            with patch("app.state.settings", mock):
                with pytest.raises(RuntimeError, match="REDIS_URL"):
                    importlib.reload(state_module)
    finally:
        # Restore module to a clean state using real settings
        importlib.reload(state_module)


def test_redis_toggle_respects_initial_when_key_missing():
    """toggle() on an unseeded key must use initial as the current value.

    Without ARGV[1] in the Lua script, `redis.call('GET', key)` returns Lua
    false for a missing key and the script unconditionally flips nil→True,
    ignoring initial.  This test catches that regression:

    initial=True, key missing → effective current = True → toggle → False
    """
    store = RedisShadowStateStore("redis://unused", initial=True, _client=_FakeRedis())
    # Key has never been set — toggle must respect initial=True and flip to False
    result = _run(store.toggle())
    assert result is False, (
        "toggle() with initial=True and unseeded key must flip True→False, "
        "not treat the missing key as False (nil→True ignoring initial)"
    )
