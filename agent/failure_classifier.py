"""Layer 8: Failure Intelligence — Phase 1 (Taxonomy) + Phase 3 (Actionability).

The core design principle: make implicit failures explicit.

Every run already carries failure signals in trace events and answer fields.
This module converts those signals into a single, queryable failure_type
that can be stored in the answer JSONB and used for clustering + ranking.

Failure type priority (earlier = higher priority, more fundamental):
  1. answer_parse_failure  — LLM could not produce valid JSON (most fundamental)
  2. structural_failure    — answer invariant failed (rare, belt-and-suspenders)
  3. grounding_failure     — evidence fabricated or source mismatch
  4. retrieval_miss        — product not found, agent has no grounding material
  5. policy_flag           — business rule triggered human review (behaviorally correct)

provider_failure is NOT classified here — it happens when agent_run() raises an
exception, which the WS/REST handler catches before runner.run() returns.
"""

from dataclasses import dataclass


@dataclass
class FailureClassification:
    failure_type: str | None    # None = success (no failure)
    failure_reason: str | None  # human-readable sub-reason

    def to_dict(self) -> dict:
        return {"type": self.failure_type, "reason": self.failure_reason}


def classify_failure(
    run_status: str,
    grounding_passed: bool,
    grounding_failures: list[dict],
    tool_result: dict | None,
    answer: dict,
) -> FailureClassification:
    """Classify the dominant failure mode of a completed runner.run() call.

    Called after validate_answer_invariants() and the cleanup pop, so all
    grounding/invariant signals have been resolved.  Returns FailureClassification
    with failure_type=None on a clean run.
    """
    # Priority 1: LLM could not produce parseable JSON
    if run_status == "parse_error":
        return FailureClassification("answer_parse_failure", "llm_output_not_json")

    # Priority 2: Structural invariant failed (rare — score/intent null post-grounding)
    if run_status == "needs_review":
        return FailureClassification("structural_failure", "invariant_check_failed")

    # Priority 3: Evidence fabricated or source citation not found in tool_result
    if not grounding_passed:
        first = grounding_failures[0] if grounding_failures else {}
        reason = first.get("reason", "evidence_mismatch")
        return FailureClassification("grounding_failure", reason)

    # Priority 4: Tool was called but found nothing — agent has no KB material
    if tool_result is not None and not tool_result.get("found"):
        return FailureClassification("retrieval_miss", "no_product_match")

    # Priority 5: Business rule triggered review (churn risk, missing info, etc.)
    if answer.get("need_human_review"):
        reason = answer.get("review_reason") or "policy_flag"
        return FailureClassification("policy_flag", reason[:120])

    return FailureClassification(None, None)


# ── Phase 3: Actionability Ranking ────────────────────────────────────────────

_ACTION_TEMPLATES: dict[str, str] = {
    "answer_parse_failure": "Harden output schema instructions in answer prompt",
    "structural_failure":   "Investigate invariant failures case by case",
    "grounding_failure":    "Improve product detail accuracy for {categories}",
    "retrieval_miss":       "Add KB coverage for {categories}",
    "policy_flag":          "Review routing/escalation policy for {categories}",
    "provider_failure":     "Investigate provider reliability / add retry budget",
}


def compute_actionability_ranking(clusters: list[dict]) -> list[dict]:
    """Rank failure clusters by impact and produce concrete action items.

    Input  (from get_failure_clusters() or eval failure_type_counts):
        [{"failure_type": str, "categories": list[str], "count": int,
          "failure_reason": str | None}, ...]

    Output (sorted by affected_runs desc):
        [{"rank": int, "action": str, "failure_type": str,
          "affected_runs": int, "estimated_impact_pct": float,
          "cumulative_coverage_pct": float, ...}, ...]

    The North Star question this answers:
        "What is the single highest-leverage thing I can fix next?"
    """
    if not clusters:
        return []

    actions = []
    for cluster in clusters:
        ft = cluster.get("failure_type") or "unknown"
        cats = cluster.get("categories") or []
        cats_str = ", ".join(str(c) for c in cats) if cats else "unclassified"
        template = _ACTION_TEMPLATES.get(ft, f"Investigate {ft}")
        action_text = template.format(categories=cats_str)

        actions.append({
            "rank": 0,
            "action": action_text,
            "failure_type": ft,
            "failure_reason": cluster.get("failure_reason"),
            "affected_categories": cats,
            "affected_runs": cluster.get("count", 0),
            "estimated_impact_pct": 0.0,
            "cumulative_coverage_pct": 0.0,
            "examples": cluster.get("examples", []),
        })

    actions.sort(key=lambda x: x["affected_runs"], reverse=True)

    total = sum(a["affected_runs"] for a in actions)
    cumulative = 0
    for i, action in enumerate(actions):
        action["rank"] = i + 1
        cumulative += action["affected_runs"]
        if total:
            action["estimated_impact_pct"] = round(action["affected_runs"] / total * 100, 1)
            action["cumulative_coverage_pct"] = round(cumulative / total * 100, 1)

    return actions
