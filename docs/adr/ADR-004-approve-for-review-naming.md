# ADR-004: `approve_for_review` vs `approve`

**Status:** Accepted  
**Date:** 2026-06-13  
**Files affected:** `agent/patch_governance.py`, `tests/test_patch_governance.py`

---

## Context

Layer 13 (Patch Governance) originally used `"approve"` as the highest governance
decision value. During architecture review, this was flagged as ambiguous:

> "If `approve` means 'ready for human review' — no problem.
>  If `approve` means 'deploy automatically' — I would object."

The word "approve" in software deployment contexts typically implies an action has
been authorized to proceed. In this system, the governance decision is **not** an
authorization to deploy — it is a signal that the patch is a candidate for human
review. The human still makes the final decision.

---

## Decision

Rename the governance decision value from `"approve"` to `"approve_for_review"`.

**Before:**
```python
_NEXT_ACTIONS = {
    "approve": ["Apply patch to agent/prompts.py ...", ...],
    ...
}
```

**After:**
```python
_NEXT_ACTIONS = {
    "approve_for_review": [
        "HUMAN REVIEW REQUIRED — do not auto-apply",
        "Apply patch to agent/prompts.py as a new shadow lane entry after human sign-off",
        ...
    ],
    ...
}
```

The first item in `next_actions` for `approve_for_review` is always:
`"HUMAN REVIEW REQUIRED — do not auto-apply"`

This makes the semantics explicit at every call site, not just in documentation.

---

## What `approve_for_review` means

```
approve_for_review ≠ "deploy this patch"
approve_for_review  = "this patch has passed empirical validation and governance
                       criteria; a human should review it and decide whether to
                       apply it to the shadow lane"
```

The auto-promote loop (validate → auto-patch → validate again) is explicitly
deferred — it would require a patch regression dataset that doesn't exist yet.
Until that dataset exists, human judgment is the final gate before any production
prompt change.

---

## Consequences

**Benefits:**
- The decision value is self-documenting — no ambiguity for new contributors or
  integrating agents reading the governance output
- `next_actions[0]` is always the human-review notice, visible in CLI output and API
  responses
- No semantic change to the decision matrix — only the name changed

**Trade-offs:**
- Longer string in decision comparisons. Mitigated by the fact that decision values
  are only compared in `_NEXT_ACTIONS[decision]` lookup and test assertions.
- All existing tests that asserted `== "approve"` needed updating (43 tests reviewed,
  ~6 assertions changed).

---

## Migration

`git grep "approve"` across `agent/` and `tests/` before and after the rename
confirmed no remaining stale references to the old value.
