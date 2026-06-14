"""Shadow evaluation state stores.

Why this exists
---------------
The shadow flag started as a module-global bool in app/state.py.  That is
correct for one worker but silently wrong with >1 worker: each process holds
its own flag, so a toggle on worker A is invisible to workers B, C, D.  The
experiment runs on ~1/N of traffic with no signal that sampling is broken.

This module defines:

  ShadowStateStore          — Protocol (structural typing)
  InMemoryShadowStateStore  — single-process (dev, tests)
  RedisShadowStateStore     — cross-process (production, multi-worker)

Store selection is the responsibility of app/state.py.
Callers use `await shadow_active()` / `await set_shadow_active(v)` / `await toggle_shadow_active()`.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class ShadowStateStore(Protocol):
    async def get_active(self) -> bool: ...
    async def set_active(self, active: bool) -> None: ...
    async def toggle(self) -> bool: ...  # atomic flip; returns new value


class InMemoryShadowStateStore:
    """Single-process store — suitable for dev and unit tests.

    Two instances are independent (intentional: mirrors the multi-worker bug
    so tests can verify that RedisShadowStateStore fixes it).

    toggle() is safe from concurrent coroutines because asyncio is
    single-threaded — no two coroutines execute the read-modify-write
    simultaneously within one process.
    """

    def __init__(self, initial: bool = False) -> None:
        self._active = initial

    async def get_active(self) -> bool:
        return self._active

    async def set_active(self, active: bool) -> None:
        self._active = active

    async def toggle(self) -> bool:
        self._active = not self._active
        return self._active


# Lua script for atomic toggle — executed server-side so no TOCTOU window
# between GET and SET even with concurrent requests across multiple workers.
#
# ARGV[1] is the Python-side initial value ("0" or "1") used when the key has
# never been written.  redis.call('GET', key) returns Lua false (not nil) for
# a missing key, so we check `current ~= false` before using it.  Without this
# a store configured with initial=True would incorrectly flip nil→True on the
# first toggle instead of True→False.
_TOGGLE_SCRIPT = """
local key  = KEYS[1]
local init = ARGV[1]
local current = redis.call('GET', key)
local effective = (current ~= false) and current or init
local new_val = (effective == '1') and '0' or '1'
redis.call('SET', key, new_val)
return new_val
"""


class RedisShadowStateStore:
    """Cross-process store backed by a single Redis key.

    All workers point at the same key so a toggle on any worker is immediately
    visible to every other worker in the fleet.

    toggle() uses a Lua script executed atomically on the Redis server,
    eliminating the read-modify-write race that non-atomic toggle would have.

    The client is created lazily so import does not open connections at startup.
    Accepts an optional _client parameter for testing (inject a fake;
    no Redis server required).

    Error handling: every Redis call is wrapped in try/except so a Redis
    outage degrades gracefully — shadow stays at `initial` value rather than
    crashing the request path.
    """

    KEY = "ai_growth_copilot:shadow_active"

    def __init__(
        self,
        redis_url: str,
        initial: bool = False,
        _client=None,   # injectable for tests — bypasses URL-based client creation
    ) -> None:
        self._redis_url = redis_url
        self._initial = initial
        self._client = _client

    def _get_client(self):
        if self._client is None:
            import redis.asyncio as aioredis
            self._client = aioredis.from_url(self._redis_url, decode_responses=True)
        return self._client

    async def get_active(self) -> bool:
        try:
            value = await self._get_client().get(self.KEY)
            if value is None:
                # First read — seed the key from the config default so all
                # workers agree before any explicit toggle.
                await self._get_client().set(self.KEY, "1" if self._initial else "0")
                return self._initial
            return value == "1"
        except Exception as exc:
            print(f"[redis:shadow] get_active failed: {exc}")
            return self._initial

    async def set_active(self, active: bool) -> None:
        try:
            await self._get_client().set(self.KEY, "1" if active else "0")
        except Exception as exc:
            print(f"[redis:shadow] set_active failed: {exc}")

    async def toggle(self) -> bool:
        """Atomically flip the flag server-side; return the new value.

        Passes self._initial as ARGV[1] so the Lua script uses the correct
        starting state when the key has not yet been seeded by get_active().
        """
        try:
            initial_arg = "1" if self._initial else "0"
            result = await self._get_client().eval(
                _TOGGLE_SCRIPT, 1, self.KEY, initial_arg
            )
            return result == "1"
        except Exception as exc:
            print(f"[redis:shadow] toggle failed: {exc}")
            return self._initial
