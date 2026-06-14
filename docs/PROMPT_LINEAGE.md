# Prompt Lineage — Content-Addressed Versioning

## Why content-addressing?

A prompt change that isn't detected is a silent regression risk. By deriving the
identifier from the content (SHA-256), two identical prompts always share one hash
regardless of when they were written. A regression diff can compare
`prompt_hashes_a` vs `prompt_hashes_b` and name exactly which role changed.

---

## Storage model

```
agent/prompts.py
├── PromptDescriptor(hash, tag, role, execution_lane)
│     hash          → 12-char hex prefix of SHA-256(system_text)
│     tag           → human display name ("route_v3", "answer_grounded_v2")
│     role          → "route" | "answer"
│     execution_lane → "production" | "shadow"
│
├── PROMPT_REGISTRY: dict[str, PromptDescriptor]
│     key = "{lane}.{role}"  e.g. "production.route", "shadow.answer"
│
└── _TEXT_REGISTRY: dict[hash, (system_text, user_template)]
      Re-read on every resolve_prompt() call → sandbox patching works
      (patching the dict is visible to all callers; patching the function reference
       would not be — see ADR-005)
```

```
prompt_registry/
└── {hash}.txt          ← content-addressed artifact
      # tag: route_v3
      # exported_at: 2026-05-14T10:22:00Z
      # ---
      <system prompt text>
```

---

## Lineage diagram

```
prompt_registry/abc123.txt   (route_v2, exported 2026-05-01)
      │
      │  [no changes]
      ▼
PROMPT_REGISTRY["production.route"].hash = "abc123"
      │
      │  eval run A → records hash "abc123" in eval_reports table
      │
      │  [prompt edited — new hash "def456"]
      ▼
PROMPT_REGISTRY["production.route"].hash = "def456"
      │
      │  eval run B → records hash "def456" in eval_reports table
      │
      ▼
compare_eval_reports(A, B)
      → changed_prompt_roles: ["route"]
      → prompt_hashes_a: {"route": "abc123", "answer": "..."}
      → prompt_hashes_b: {"route": "def456", "answer": "..."}
```

---

## Sandbox patching (Layer 12)

When `patch_validator.py` needs to test a proposed patch *without* writing to disk:

```python
@contextmanager
def _sandbox_prompt_patch(patched_prompts: dict[str, str]):
    saved = {}
    for role, new_system in patched_prompts.items():
        entry = PROMPT_REGISTRY[f"production.{role}"]
        saved[entry.hash] = _TEXT_REGISTRY[entry.hash]      # save original
        _TEXT_REGISTRY[entry.hash] = (new_system, original_user)  # patch in-memory
    try:
        yield
    finally:
        for h, pair in saved.items():
            _TEXT_REGISTRY[h] = pair                        # always restore
```

The eval harness calls `resolve_prompt(role)` which reads `_TEXT_REGISTRY` on every
call → sees the patched version for the duration of the context manager, then
restores atomically. No disk writes, no service restarts.

---

## Rollback procedure

When `govern()` produces `approve_for_review`, `_build_rollback_plan()` captures the
**current production hashes at decision time**:

```
Rollback instructions (captured at governance time):
  • Restore production.answer to hash "abc123" (tag: "answer_v2")
  • Remove the appended patch text from agent/prompts.py
  • Rebuild PROMPT_HASHES and restart the service
```

This ensures the rollback target is unambiguous even if a later session changes the
production hash before the patch is applied.

---

## Lineage DB records

```sql
-- prompt_lineage table (written by eval/run_eval.py)
run_id      TEXT    -- sha256 of eval run content
route_hash  TEXT    -- hash of production.route at eval time
answer_hash TEXT    -- hash of production.answer at eval time
created_at  TIMESTAMPTZ

-- eval_reports table
run_id       TEXT
report_json  JSONB  -- full eval output including prompt_hashes

-- regression_diffs table
baseline_run_id   TEXT
candidate_run_id  TEXT
diff_json         JSONB  -- includes changed_prompt_roles, prompt_hashes_a/b
```
