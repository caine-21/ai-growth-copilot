"""Shared lineage utilities — imported by both eval/ and app/db/.

Kept in agent/ (the shared core layer) so neither eval/ nor app/db/
has to import from the other, avoiding import cycles.

Dependency direction:
    eval/compare_eval_reports.py  ──┐
                                    ├── agent/lineage.py
    app/db/raw.py                  ──┘
"""

import hashlib
import json


def run_id(report: dict) -> str:
    """Stable 12-char identifier for an eval report, based on its content identity.

    Identity = (prompt_hashes, dataset_hash).  Two runs with the same prompts
    and same data produce the same run_id — intentional: they are the same
    "experiment configuration" even if they ran at different wall-clock times.
    """
    key = json.dumps(
        {"prompt_hashes": report.get("prompt_hashes", {}),
         "dataset_hash":  report.get("dataset_hash")},
        sort_keys=True,
    )
    return hashlib.sha256(key.encode()).hexdigest()[:12]
