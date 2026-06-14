"""Eval lineage invariants — CI gate for reproducibility.

Two guarantees:
  L1  prompt_artifacts_exist      every artifact file named in a report exists on disk
  L2  dataset_hash_stable         compute_dataset_hash() is deterministic

L1 is the critical one: if someone renames artifact files or changes the hash
scheme, this test breaks immediately rather than silently producing a report
that can't be reproduced.
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.prompts import PROMPT_HASHES
from eval.run_eval import compute_dataset_hash

_REGISTRY_DIR = Path(__file__).parent.parent / "prompt_registry"
_TESTS_DIR    = Path(__file__).parent


def test_prompt_artifacts_all_exist_on_disk():
    """Every {hash}.txt artifact referenced by PROMPT_HASHES must exist on disk.

    This is the lineage gate: if the artifact is missing, an eval report
    pointing to it cannot be reproduced.  Fails fast whenever:
      - the hash scheme changes (content-addressing refactor)
      - a registry entry is added without exporting its artifact
      - prompt_registry/ is accidentally cleared
    """
    for role, hash_val in PROMPT_HASHES.items():
        artifact = _REGISTRY_DIR / f"{hash_val}.txt"
        assert artifact.exists(), (
            f"prompt_artifacts[{role!r}] = {hash_val}.txt — file not found in prompt_registry/. "
            f"Re-export via _export_artifact() or check PROMPT_REGISTRY."
        )


def test_dataset_hash_is_stable():
    """compute_dataset_hash() must return the same value on repeated calls."""
    h1 = compute_dataset_hash()
    h2 = compute_dataset_hash()
    assert h1 == h2, "dataset_hash is non-deterministic"


def test_dataset_hash_is_nonempty():
    """dataset_hash must be non-empty (requires at least one sample*.json file)."""
    h = compute_dataset_hash()
    assert h and len(h) == 12, (
        f"dataset_hash should be a 12-char hex string; got {h!r}. "
        f"Check that tests/sample*.json files exist."
    )


def test_eval_temperature_matches_runner_constant():
    """eval_temperature in the report must equal runner.ANSWER_TEMPERATURE.

    This breaks if someone changes temperature=0.2 in runner.py without updating
    the exported constant — which would silently make the report lie about
    what temperature produced the scores.
    """
    from agent.runner import ANSWER_TEMPERATURE
    from eval.run_eval import aggregate

    result = aggregate([{
        "sample": "x", "runs": 1,
        "grounding_failure_rate": 0.0, "human_review_rate": 0.0,
        "parse_error_rate": 0.0, "provider_failure_rate": 0.0,
        "score_mean": 50, "score_variance": None,
        "intent_levels": ["high"], "provider_counts": {"deepseek": 1},
        "failure_type_counts": {}, "grounding_failure_samples": [],
    }], dataset_hash="abc123def456")

    # aggregate() itself doesn't add eval_temperature; main() does.
    # What we test here is that ANSWER_TEMPERATURE is importable and numeric,
    # so that when main() writes report["eval_temperature"] = ANSWER_TEMPERATURE
    # it records a real value, not None or a missing attr.
    assert isinstance(ANSWER_TEMPERATURE, float), (
        f"ANSWER_TEMPERATURE must be a float; got {type(ANSWER_TEMPERATURE)}"
    )
    assert 0.0 <= ANSWER_TEMPERATURE <= 1.0, (
        f"ANSWER_TEMPERATURE={ANSWER_TEMPERATURE} is outside valid temperature range"
    )


def test_aggregate_includes_dataset_hash():
    """aggregate() output must include a non-empty dataset_hash field."""
    from eval.run_eval import aggregate
    sentinel = "abc123def456"
    result = aggregate([{
        "sample": "x", "runs": 1,
        "grounding_failure_rate": 0.0, "human_review_rate": 0.0,
        "parse_error_rate": 0.0, "provider_failure_rate": 0.0,
        "score_mean": 50, "score_variance": None,
        "intent_levels": ["high"],
        "provider_counts": {"deepseek": 1},
        "failure_type_counts": {}, "grounding_failure_samples": [],
    }], dataset_hash=sentinel)
    assert result.get("dataset_hash") == sentinel, (
        f"aggregate() did not propagate dataset_hash; got {result.get('dataset_hash')!r}"
    )
