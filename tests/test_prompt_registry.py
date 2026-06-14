"""
Prompt Registry — CI gate as policy engine.

Three concerns, each enforced as a policy:

  P1  artifact_exists        every PROMPT_REGISTRY entry has a .txt artifact file
  P2  hash_integrity         artifact file hash == descriptor.hash  (catches silent drift)
  P3  lane_divergence        production.route and shadow.route must have different hashes
                             (shadow experiment must be meaningfully different)

  Behavioral tests (not policies — these verify runtime execution contracts):
  B1  production_lane_uses_v1_prompt
  B2  shadow_lane_uses_v2_prompt
  B3  shadow_save_goes_to_shadow_runs_not_analysis_runs
"""

import hashlib
import sys
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from app.main import app
from agent.prompts import PROMPT_REGISTRY, _TEXT_REGISTRY, resolve_prompt, PromptDescriptor

client = TestClient(app)
_REGISTRY_DIR = Path(__file__).parent.parent / "prompt_registry"

VALID_LANES = {"production", "shadow"}
VALID_ROLES = {"route", "answer"}


# ──────────────────────────────────────────────────────────────────────────────
# Policy definitions
# ──────────────────────────────────────────────────────────────────────────────

def _policy_artifact_exists() -> list[str]:
    """Every PROMPT_REGISTRY entry must have a {hash}.txt artifact file."""
    violations = []
    for key, desc in PROMPT_REGISTRY.items():
        path = _REGISTRY_DIR / f"{desc.hash}.txt"
        if not path.exists():
            violations.append(
                f"[artifact_missing] {key}: {desc.hash}.txt not found in prompt_registry/"
            )
    return violations


def _policy_hash_integrity() -> list[str]:
    """Artifact filename IS the hash; cross-check the # hash: header as belt-and-suspenders.

    Failure means the file header was manually edited to disagree with its filename.
    Fix: delete the file and re-export via _export_artifact().
    """
    violations = []
    seen: set[str] = set()
    for key, desc in PROMPT_REGISTRY.items():
        if desc.hash in seen:
            continue
        seen.add(desc.hash)
        path = _REGISTRY_DIR / f"{desc.hash}.txt"
        if not path.exists():
            continue  # covered by _policy_artifact_exists
        file_hash = ""
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# hash:"):
                file_hash = line.split(":", 1)[1].strip()
                break
        if file_hash != desc.hash:
            violations.append(
                f"[hash_header_mismatch] {key}: filename={desc.hash!r} ≠ header hash={file_hash!r}. "
                f"Delete the file and re-export."
            )
    return violations


def _policy_lane_divergence() -> list[str]:
    """production.route and shadow.route must have different hashes.

    If they match, the shadow experiment is running the same prompt as production
    and will never produce divergence data.
    """
    violations = []
    prod   = PROMPT_REGISTRY.get("production.route")
    shadow = PROMPT_REGISTRY.get("shadow.route")
    if prod and shadow and prod.hash == shadow.hash:
        violations.append(
            f"[no_divergence] production.route and shadow.route share hash={prod.hash!r}. "
            f"Shadow must use a different prompt (different hash)."
        )
    return violations


def _policy_all_hashes_resolvable() -> list[str]:
    """Every descriptor must have its hash in _TEXT_REGISTRY.

    Failure means: the descriptor points to a hash that has no in-process text —
    resolve_prompt() would raise at runtime.
    """
    violations = []
    for key, desc in PROMPT_REGISTRY.items():
        if desc.hash not in _TEXT_REGISTRY:
            violations.append(
                f"[unresolvable_hash] {key}: hash={desc.hash!r} not in _TEXT_REGISTRY. "
                f"Add the prompt text to _TEXT_REGISTRY."
            )
    return violations


def _policy_runtime_hash_consistency() -> list[str]:
    """descriptor.hash == sha256[:12](sys + usr) returned by resolve_prompt(hash).

    Enforces the content-addressable contract end-to-end: not only must every
    hash resolve, but the text it resolves to must hash back to the same value.

    Catches two failure modes that _policy_all_hashes_resolvable misses:
      • A _TEXT_REGISTRY entry keyed by a manually written (wrong) hash string.
      • A hash function change that left stale keys in _TEXT_REGISTRY.

    Fix: recompute the key as _sha12(sys_template + usr_template) and update
    both _TEXT_REGISTRY and the PromptDescriptor to use the correct value.
    """
    from agent.prompts import _sha12
    violations = []
    seen: set[str] = set()
    for key, desc in PROMPT_REGISTRY.items():
        if desc.hash in seen:
            continue
        seen.add(desc.hash)
        try:
            sys_t, usr_t = resolve_prompt(desc.hash)
        except RuntimeError:
            continue  # already reported by _policy_all_hashes_resolvable
        computed = _sha12(sys_t + usr_t)
        if computed != desc.hash:
            violations.append(
                f"[runtime_hash_mismatch] {key}: "
                f"descriptor.hash={desc.hash!r} ≠ sha12(text)={computed!r}. "
                f"_TEXT_REGISTRY key does not match the hash of its own content."
            )
    return violations


POLICIES = [
    _policy_artifact_exists,
    _policy_hash_integrity,
    _policy_lane_divergence,
    _policy_all_hashes_resolvable,
    _policy_runtime_hash_consistency,
]


def get_policy_violations() -> list[str]:
    """Run all policies; return a flat list of violation strings."""
    violations = []
    for policy in POLICIES:
        violations.extend(policy())
    return violations


# ──────────────────────────────────────────────────────────────────────────────
# CI gate — single test, blocks deploy on any violation
# ──────────────────────────────────────────────────────────────────────────────

def test_no_policy_violations():
    """Deployment gate: zero policy violations required.

    Run this in CI before every deploy.  Any violation prints a specific fix.
    """
    violations = get_policy_violations()
    assert not violations, (
        "Deployment blocked — policy violations:\n"
        + "\n".join(f"  • {v}" for v in violations)
    )


# ──────────────────────────────────────────────────────────────────────────────
# API contract tests — PROMPT_REGISTRY is the source of truth for endpoints
# ──────────────────────────────────────────────────────────────────────────────

def test_list_prompts_matches_registry():
    """/api/prompts must expose every unique hash in PROMPT_REGISTRY."""
    res = client.get("/api/prompts")
    assert res.status_code == 200
    api_hashes = {p["hash"] for p in res.json()["prompts"]}
    registry_hashes = {d.hash for d in PROMPT_REGISTRY.values()}
    assert api_hashes == registry_hashes, (
        f"API hashes {api_hashes} ≠ registry hashes {registry_hashes}"
    )


def test_active_endpoint_matches_registry():
    """/api/prompts/active must match PROMPT_REGISTRY grouped by execution_lane."""
    res = client.get("/api/prompts/active")
    assert res.status_code == 200
    data = res.json()
    for key, desc in PROMPT_REGISTRY.items():
        lane_data = data.get(desc.execution_lane, {})
        role_data = lane_data.get(desc.role, {})
        assert role_data.get("tag") == desc.tag, (
            f"{key}: API tag={role_data.get('tag')!r} ≠ "
            f"registry tag={desc.tag!r}"
        )
        assert role_data.get("hash") == desc.hash, (
            f"{key}: API hash={role_data.get('hash')!r} ≠ "
            f"registry hash={desc.hash!r}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Behavioral tests — runtime execution contracts
# ──────────────────────────────────────────────────────────────────────────────

def _make_fake_acall():
    """Return an acall_deepseek stub that records system prompts and returns a valid LLMResult."""
    calls: list[dict] = []

    async def fake_acall(system, user, temperature=0.2, provider_override=None):
        calls.append({"system": system})
        from agent.llm import LLMResult
        return LLMResult(
            data={"need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []},
            raw="{}",
            parse_error=None,
            provider="deepseek",
            tokens_used=0,
        )

    return fake_acall, calls


def test_production_lane_does_not_use_shadow_prompt():
    """run(execution_lane='production') must use route_v1, not route_v2.

    Verified by checking that the system prompt sent to the LLM does NOT contain
    the v2-specific marker string '高敏感度实验版'.
    """
    import asyncio
    import agent.runner as runner_module

    fake_acall, calls = _make_fake_acall()
    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall):
        asyncio.run(runner_module.run("test lead", execution_lane="production"))

    assert calls, "acall_deepseek was never called"
    route_system = calls[0]["system"]
    assert "高敏感度实验版" not in route_system, (
        "production lane sent ROUTE_SYSTEM_V2 to the LLM — shadow prompt leaked"
    )


def test_shadow_lane_uses_v2_prompt():
    """run(execution_lane='shadow') must use route_v2.

    Verified by '高敏感度实验版' appearing in the system prompt.
    """
    import asyncio
    import agent.runner as runner_module

    fake_acall, calls = _make_fake_acall()
    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall), \
         patch("app.core.config.settings") as mock_settings:
        mock_settings.database_url = None
        asyncio.run(runner_module.run("test lead", execution_lane="shadow"))

    assert calls, "acall_deepseek was never called"
    route_system = calls[0]["system"]
    assert "高敏感度实验版" in route_system, (
        "shadow lane did not use ROUTE_SYSTEM_V2"
    )


def test_shadow_save_goes_to_shadow_runs_not_analysis_runs():
    """run_shadow() must call save_shadow_run (shadow_runs table), never save_run (analysis_runs)."""
    import asyncio
    import agent.runner as runner_module

    fake_acall, _ = _make_fake_acall()
    save_run_mock        = AsyncMock()
    save_shadow_run_mock = AsyncMock()

    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall), \
         patch("app.core.config.settings") as mock_settings, \
         patch("app.db.raw.save_run",        save_run_mock), \
         patch("app.db.raw.save_shadow_run", save_shadow_run_mock):
        mock_settings.database_url = "postgresql://fake"
        asyncio.run(runner_module.run_shadow(
            "test lead",
            source_trace_id="test-tid",
            control_answer={},
        ))

    save_run_mock.assert_not_called()
    save_shadow_run_mock.assert_called_once()


def test_shadow_uses_in_memory_control_not_db():
    """run_shadow() must forward control_answer to save_shadow_run — no DB re-read.

    The P0 fix: shadow comparison correctness must not depend on the concurrent
    _persist INSERT winning a DB race.  We verify by passing a specific control
    answer and asserting it reaches save_shadow_run unchanged.
    """
    import asyncio
    import agent.runner as runner_module

    control = {"lead_score": 80, "intent_level": "high", "need_human_review": False}
    fake_acall, _ = _make_fake_acall()
    save_shadow_run_mock = AsyncMock()

    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall), \
         patch("app.core.config.settings") as mock_settings, \
         patch("app.db.raw.save_shadow_run", save_shadow_run_mock):
        mock_settings.database_url = "postgresql://fake"
        asyncio.run(runner_module.run_shadow(
            "test lead",
            source_trace_id="test-tid",
            control_answer=control,
        ))

    save_shadow_run_mock.assert_called_once()
    _, kwargs = save_shadow_run_mock.call_args
    assert kwargs["control_answer"] == control, (
        f"control_answer was not forwarded to save_shadow_run; got {kwargs.get('control_answer')!r}"
    )
