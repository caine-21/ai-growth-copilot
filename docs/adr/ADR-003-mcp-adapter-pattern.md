# ADR-003: MCP Adapter/Server Split

**Status:** Accepted  
**Date:** 2026-05-20  
**Files affected:** `app/mcp_tools.py`, `mcp_server.py`

---

## Context

Layer 10 exposes the system's data surface (eval reports, failure clusters,
regression history, prompt registry) as Model Context Protocol (MCP) tools so
that external agents (Claude Desktop, MCP clients) can consume them.

The `mcp` package may not install on Python 3.14 (compatibility unconfirmed at
time of implementation). Additionally, MCP tool tests should not require a live
`FastMCP` server to run.

---

## Decision

**Split MCP into two files:**

`app/mcp_tools.py` — **adapter layer** (zero `mcp` dependency)
- Contains all tool logic as plain async/sync Python functions
- Returns a consistent envelope: `{"status": "ok"|"not_found"|"error", "data": ...}`
- Imports only from existing `app/db/raw.py`, `agent/prompts.py`, `tools/query_product.py`
- Fully testable without `mcp` or a running server

`mcp_server.py` (repo root) — **thin FastMCP wrapper**
- Imports `FastMCP` from `mcp.server.fastmcp`
- Each `@mcp.tool()` function is a one-liner: `return await faq_search(query)`
- `if __name__ == "__main__": mcp.run()` (stdio transport)
- If `mcp` not installed → only `mcp_server.py` fails; everything else still works

```
app/mcp_tools.py          ←── all business logic, testable standalone
      ↑
mcp_server.py             ←── thin @mcp.tool() wrappers, requires mcp package
```

### Consistent response envelope

Every tool returns:
```python
{"status": "ok",        "data": <typed payload>, "error": None}
{"status": "not_found", "data": None,            "error": None}
{"status": "error",     "data": None,            "error": "<exception message>"}
```

Helpers: `_ok(data)`, `_not_found()`, `_error(msg)`. No tool returns a bare `{}`
or ad-hoc error structure. DB-backed tools catch exceptions → `_error(str(exc))`.

### Hash-free public API

`prompt_registry()` and `get_prompt(registry_key)` expose `registry_key`, `tag`,
`role`, `execution_lane` — never the raw content hash. The MCP surface is decoupled
from the content-addressing scheme; a future hash algorithm change is invisible to
consumers.

---

## Consequences

**Benefits:**
- `app/mcp_tools.py` tests run without `mcp` installed — `pytest.importorskip("mcp")`
  guards only the smoke test for `mcp_server.py`
- Tool logic is testable with standard `unittest.mock` and `asyncio.run()`
- If `mcp` is never compatible with Python 3.14, the entire data surface remains
  accessible via FastAPI endpoints — the MCP layer is additive, not foundational

**Trade-offs:**
- Two files to maintain instead of one. Mitigated by keeping `mcp_server.py` trivial
  (one-liner wrappers only).

---

## Alternatives rejected

**Single file with `mcp` import at top level:** Rejected because if `mcp` import
fails, all tool logic in that file becomes inaccessible — including things used by
FastAPI routes and tests. The split ensures `mcp` is a soft dependency.

**Pydantic models for tool responses:** Rejected per ADR-001 principle. Tool data
comes from the DB as `dict`/`list[dict]`. Adding a pydantic round-trip (`dict →
model → dict`) adds runtime cost with no benefit. TypedDict annotations provide
the schema contract at zero runtime cost.
