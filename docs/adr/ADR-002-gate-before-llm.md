# ADR-002: Gate Before LLM ("Refuse Before Hallucinate")

**Status:** Accepted  
**Date:** 2026-05-18  
**Layers affected:** 10 (regression reviewer), 11 (prompt engineer), 12 (patch validator)

---

## Context

Every LLM-backed layer in the improvement loop (Layers 10, 11, 12) has the
potential to receive malformed, incomplete, or logically invalid input. If the LLM
is called with bad input:

1. It may return a plausible-sounding but wrong output (hallucination)
2. The error is silent — the caller gets a structured JSON response with no signal
   that the inputs were invalid
3. The bad output propagates downstream (a hallucinated patch gets validated and
   governed as if it were real)

The principle "garbage in, garbage out" applies with amplification in LLM pipelines:
the LLM will confidently fill gaps in bad input.

---

## Decision

Every LLM-backed layer has a **deterministic refusal gate** that runs before any
LLM call. The gate returns a refusal result immediately, without calling the LLM.

### Gate locations and conditions

**Layer 10 — regression_reviewer.py**
```python
def _validate_diff_for_review(diff) -> str | None:
    # Returns refusal_reason (str) or None
    if any(w["severity"] == "HIGH" for w in diff.get("warnings", [])):
        return "dataset_hash mismatch — comparison is invalid"
    if not diff.get("lineage") or not diff.get("prompt_hashes_a"):
        return "incomplete lineage — cannot attribute regression to prompt changes"
    if not diff.get("baseline_run_id") or not diff.get("candidate_run_id"):
        return "missing baseline or candidate run ID"
    return None
```

**Layer 11 — prompt_engineer.py**
```python
def _validate_inputs(review, failure_clusters) -> str | None:
    if review.get("recommendation") == "invalid_comparison": return "..."
    if review.get("recommendation") == "accept" and not failure_clusters: return "..."
    if not failure_clusters: return "..."
    return None
```

**Layer 12 — patch_validator.py**
```python
def _validate_proposal(proposal) -> str | None:
    if proposal.get("refused"): return "proposal.refused is True"
    if proposal.get("parse_error"): return "proposal has parse_error"
    if not proposal.get("proposed_patch", "").strip(): return "proposed_patch is empty"
    if proposal.get("target_prompt") not in _KNOWN_ROLES: return "target_prompt is invalid"
    return None
```

### Test assertion pattern

Every gate test asserts **zero LLM calls**:

```python
def test_refused_proposal_never_runs_eval(self):
    mock_eval = AsyncMock()
    with patch("agent.patch_validator._run_sandbox_eval", mock_eval):
        result = asyncio.run(validate_patch(refused_proposal, baseline))
    assert result["refused"] is True
    mock_eval.assert_not_called()   # ← the important assertion
```

---

## Consequences

**Benefits:**
- Bad input is an explicit `refused: True` result with a human-readable reason
- LLM cost is zero for invalid inputs (no wasted API calls)
- Tests can verify gate logic without LLM mocking complexity
- Downstream layers receive only clean inputs — the gate is a contract boundary

**Trade-offs:**
- Gate conditions must be maintained as the input schemas evolve
- A gate that is too strict will refuse valid-but-unusual inputs (false refusals).
  Mitigated by keeping gate conditions structural (field presence, enum membership)
  rather than semantic (content quality).

---

## Alternatives rejected

**No gate — let the LLM handle bad input:** Rejected because hallucinated outputs
from bad inputs are structurally valid JSON and will propagate through the pipeline
silently. The system would produce governance decisions based on hallucinated patches.

**LLM-assessed input quality:** "Ask the LLM whether the input is valid before
processing it." Rejected because: adds an extra LLM call per bad input, and LLM
quality assessment is itself non-deterministic.
