# ADR-005: Patch `_TEXT_REGISTRY` for Sandbox, Not `resolve_prompt`

**Status:** Accepted  
**Date:** 2026-05-22  
**Files affected:** `agent/patch_validator.py`, `agent/prompts.py`

---

## Context

Layer 12 (Patch Validation) needs to test a proposed patch in-memory — apply the
patch to the active prompt, re-run the eval harness, then restore the original.
This must work without writing to disk, without modifying `agent/prompts.py`, and
without restarting the service.

Two approaches were considered:

**Option A:** Patch `resolve_prompt` itself  
```python
# In the test or sandbox:
import agent.prompts
agent.prompts.resolve_prompt = lambda role: patched_text
```

**Option B:** Patch `_TEXT_REGISTRY` (the dict that `resolve_prompt` reads)  
```python
agent.prompts._TEXT_REGISTRY[entry.hash] = (new_system, original_user)
```

---

## Decision

**Use Option B: patch `_TEXT_REGISTRY`.**

### Why Option A fails

`agent/runner.py` imports `resolve_prompt` with:
```python
from agent.prompts import resolve_prompt
```

This binds `runner.resolve_prompt` to the **function object** at import time. After
import, `runner.resolve_prompt` is a direct reference to the original function.

Patching `agent.prompts.resolve_prompt` replaces the module attribute, but
`runner.py`'s local binding still points to the original function object.
The runner never sees the patch.

```
After: agent.prompts.resolve_prompt = patched_fn
       ↑ replaced in module namespace

runner.resolve_prompt → original_fn   ← still bound to original
```

### Why Option B works

`resolve_prompt()` reads `_TEXT_REGISTRY` on **every call**:

```python
def resolve_prompt(role: str) -> tuple[str, str]:
    entry = PROMPT_REGISTRY[f"production.{role}"]
    return _TEXT_REGISTRY[entry.hash]   # reads dict on every call
```

`_TEXT_REGISTRY` is a mutable dict. Patching a value in it is visible to all
callers — including `runner.py` — because every call re-reads from the same dict
object (not a cached reference).

```
_TEXT_REGISTRY["abc123"] = (new_system, original_user)   # patch

runner.py calls resolve_prompt("answer")
→ reads PROMPT_REGISTRY["production.answer"].hash = "abc123"
→ reads _TEXT_REGISTRY["abc123"]   ← sees the patch ✓
```

### Implementation

```python
@contextmanager
def _sandbox_prompt_patch(patched_prompts: dict[str, str]):
    import agent.prompts as _p
    saved: dict[str, tuple[str, str]] = {}
    for role, new_system in patched_prompts.items():
        entry = _p.PROMPT_REGISTRY.get(f"production.{role}")
        if not entry:
            continue
        original_pair = _p._TEXT_REGISTRY[entry.hash]
        saved[entry.hash] = original_pair
        _p._TEXT_REGISTRY[entry.hash] = (new_system, original_pair[1])
    try:
        yield
    finally:
        for h, pair in saved.items():
            _p._TEXT_REGISTRY[h] = pair        # always restore
```

The `finally` block guarantees restoration even if the eval harness raises.

---

## Consequences

**Benefits:**
- Sandbox patching works correctly with the existing import pattern in `runner.py`
- No disk writes, no service restarts, no prompt file mutations
- Fully reversible via `finally` — parallel test runs are safe (each patches then
  restores before the next test runs, assuming sequential execution)

**Trade-offs:**
- The sandbox relies on `_TEXT_REGISTRY` being a module-level mutable dict, not a
  frozen dict or immutable mapping. If `_TEXT_REGISTRY` is ever replaced with an
  immutable type, the sandbox mechanism must be updated.
- Parallel eval runs with sandbox patches could interfere (two tests patching the
  same hash simultaneously). Current test suite runs sequentially; not an issue yet.
  If concurrent sandbox evals are needed, the dict must be replaced with a
  thread-local or per-call copy.

---

## Rule for future changes to `agent/prompts.py`

`_TEXT_REGISTRY` must remain a mutable module-level dict. If the storage mechanism
changes (e.g., lazy loading, immutable mapping), update `_sandbox_prompt_patch`
in `agent/patch_validator.py` first and verify sandbox tests still pass.
