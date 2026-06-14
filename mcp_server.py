"""MCP Server — stdio transport entry point.

Registers every tool from app/mcp_tools.py as an MCP tool.
The tool bodies live in app/mcp_tools.py (zero mcp dependency) so they can be
unit-tested without this package or a running server.

Usage:
    py mcp_server.py            # starts stdio server (e.g. for Claude Desktop)

Claude Desktop config (~/.claude/claude_desktop_config.json):
    {
        "mcpServers": {
            "ai-growth-copilot-eval": {
                "command": "py",
                "args": ["<absolute-path>/mcp_server.py"]
            }
        }
    }

Tool surface:
    mcp_faq_search          — product KB keyword search
    mcp_regression_history  — recent regression diffs (DB)
    mcp_failure_timeline    — failure rates by day (DB)
    mcp_failure_clusters    — failure × category clusters (DB)
    mcp_prompt_registry     — list all registered prompts
    mcp_get_prompt          — full prompt text by registry_key
    mcp_latest_eval_report  — most recent eval summary
    mcp_list_eval_reports   — bounded list of eval summaries
    mcp_get_eval_report     — full eval report by run_id
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from mcp.server.fastmcp import FastMCP

from app.mcp_tools import (
    faq_search,
    failure_clusters,
    failure_timeline,
    get_eval_report,
    get_prompt,
    latest_eval_report,
    list_eval_reports,
    prompt_registry_list,
    regression_history,
)

mcp = FastMCP("ai-growth-copilot-eval")


@mcp.tool()
async def mcp_faq_search(query: str, categories: list[str] | None = None) -> dict:
    """Search the product FAQ / knowledge base for matching products.

    Uses keyword matching over the product catalog.
    Returns: {status, data: {found, matches, source, query}}
    """
    return await faq_search(query, categories)


@mcp.tool()
async def mcp_regression_history(limit: int = 30) -> dict:
    """Return recent eval regression diffs, newest first.

    Each entry shows new_failures, fixed_failures, net_delta, and which prompt roles changed.
    Returns: {status, data: list of regression records}
    """
    return await regression_history(limit)


@mcp.tool()
async def mcp_failure_timeline(days: int = 30) -> dict:
    """Failure type rates by day for trend visualization.

    Answers: "Is hallucination_rate trending up? Is retrieval_miss improving?"
    Returns: {status, data: list of {day, failure_type, failure_count, rate_pct}}
    """
    return await failure_timeline(days)


@mcp.tool()
async def mcp_failure_clusters(limit: int = 50) -> dict:
    """Failure type × intent-category clusters with representative examples.

    Used for actionability ranking: "which failure type to fix first?"
    Returns: {status, data: list of {failure_type, categories, count, examples}}
    """
    return await failure_clusters(limit)


@mcp.tool()
def mcp_prompt_registry() -> dict:
    """List all registered prompts: registry_key, tag, role, execution_lane.

    NOTE: hash is NOT in the response — use registry_key with mcp_get_prompt.
    Returns: {status, data: list of prompt descriptors}
    """
    return prompt_registry_list()


@mcp.tool()
def mcp_get_prompt(registry_key: str) -> dict:
    """Return the full system + user prompt text for a registry_key.

    Examples: registry_key = "production.route" or "shadow.answer"
    Returns: {status, data: {registry_key, tag, role, execution_lane, system, user}}
    """
    return get_prompt(registry_key)


@mcp.tool()
def mcp_latest_eval_report() -> dict:
    """Return the most recent eval report summary.

    Returns: {status, data: {run_id, timestamp, total_runs, failure_type_breakdown}}
    """
    return latest_eval_report()


@mcp.tool()
def mcp_list_eval_reports(limit: int = 20) -> dict:
    """Return a bounded list of eval report summaries (never full payloads).

    Use mcp_get_eval_report(run_id) to fetch a full report.
    Returns: {status, data: list of {run_id, timestamp, total_runs, failure_type_breakdown}}
    """
    return list_eval_reports(limit)


@mcp.tool()
def mcp_get_eval_report(run_id: str) -> dict:
    """Return a full eval report by run_id (from mcp_list_eval_reports).

    Returns: {status, data: full report dict} or {status: not_found}
    """
    return get_eval_report(run_id)


if __name__ == "__main__":
    mcp.run()
