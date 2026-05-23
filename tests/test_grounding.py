"""
2 load-bearing invariant tests for enforce_grounding.

test_fabricated_source_fails  — Gap-C regression guard:
    fabricated source format must be detected, not silently skipped.

test_valid_evidence_passes    — baseline:
    well-formed evidence pointing to real tool_result field must pass.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.grounding import enforce_grounding

MOCK_TOOL_RESULT = {
    "found": True,
    "matches": [
        {
            "name": "AI客服解决方案",
            "description": "全渠道AI客服",
            "use_cases": ["售后咨询自动化", "FAQ知识库"],
        }
    ],
}


def test_fabricated_source_fails():
    """
    LLM invents a free-text source like 'my_knowledge' that doesn't match the
    expected 'tool:query_product#products[i].field' pattern.
    Before Gap-C fix: silently continue → grounding_passed=True (false pass).
    After fix: unparseable_source appended → grounding_passed=False.
    """
    answer = {
        "lead_score": 70,
        "intent_level": "high",
        "evidence": [
            {"field": "use_cases", "value": "售后咨询", "source": "my_knowledge"}
        ],
    }
    result = enforce_grounding(answer, MOCK_TOOL_RESULT)
    assert result.get("_grounding_passed") is False, (
        "fabricated source should fail grounding, not be silently skipped"
    )
    assert result.get("need_human_review") is True


def test_valid_evidence_passes():
    """
    Well-formed evidence pointing to an existing field in tool_result must pass.
    Baseline: Gap-C fix must not over-reject legitimate citations.
    """
    answer = {
        "lead_score": 75,
        "intent_level": "high",
        "evidence": [
            {
                "field": "use_cases",
                "value": "售后咨询自动化",
                "source": "tool:query_product#products[0].use_cases",
            }
        ],
    }
    result = enforce_grounding(answer, MOCK_TOOL_RESULT)
    assert result.get("_grounding_passed") is True, (
        "valid evidence with correct source path should pass grounding"
    )
    assert not result.get("need_human_review")
