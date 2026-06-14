"""Eval harness — batch runner for ai-growth-copilot.

Loads test cases from tests/sample*.json, runs each through the full
agent pipeline N times, and emits structured metrics.

Metrics
-------
grounding_failure_rate  fraction of runs where grounding validator rejected ≥1 claim
human_review_rate       fraction where need_human_review=True
score_variance          std dev of lead_score per sample (measures prompt stability)
parse_error_rate        fraction where LLM returned unparseable JSON

Usage
-----
    py eval/run_eval.py                  # 3 runs per sample (default)
    py eval/run_eval.py --runs 1         # single pass, faster
    py eval/run_eval.py --out results.json
"""

import argparse
import asyncio
import hashlib
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from agent.runner import run as agent_run, ANSWER_TEMPERATURE
from agent.prompts import PROMPT_HASHES
from agent.failure_classifier import compute_actionability_ranking

TESTS_DIR = Path(__file__).parent.parent / "tests"
DEFAULT_RUNS = 3


# ── dataset hash ──────────────────────────────────────────────────────────────

def compute_dataset_hash() -> str:
    """SHA256[:12] of the canonical JSON of all sample*.json files, sorted by filename.

    Uses json.dumps(sort_keys=True, separators=(',', ':')) so whitespace changes,
    indentation differences, and key reordering produce the same hash.
    Only semantic content changes (lead_text, expected fields) shift the hash.
    """
    parts = []
    for p in sorted(TESTS_DIR.glob("sample*.json")):
        parsed = json.loads(p.read_text(encoding="utf-8"))
        parts.append(json.dumps(parsed, sort_keys=True, separators=(",", ":")))
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:12]


# ── sample loading ────────────────────────────────────────────────────────────

def load_samples() -> list[dict]:
    samples = []
    for p in sorted(TESTS_DIR.glob("sample*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        samples.append({"name": p.stem, "lead_text": data["lead_text"]})
    return samples


# ── single run ────────────────────────────────────────────────────────────────

async def _run_once(lead_text: str, provider_override: str | None = None) -> dict:
    """Run the full agent pipeline and extract eval-relevant signals."""
    try:
        result = await agent_run(lead_text, provider_override=provider_override)
        answer = result["answer"]
        trace = result["trace"]

        grounding_event = next(
            (e for e in trace if e.get("step") == "grounding_check"), {}
        )
        grounding_passed = grounding_event.get("data", {}).get("passed", True)
        grounding_failures = grounding_event.get("data", {}).get("failures", [])

        answer_event = next(
            (e for e in trace if e.get("step") == "answer_generated"), {}
        )
        provider = answer_event.get("data", {}).get("provider", "deepseek")

        return {
            "ok": True,
            "run_status": result["run_status"],
            "failure_type": result.get("failure_type"),
            "lead_score": answer.get("lead_score"),
            "intent_level": answer.get("intent_level"),
            "confidence": answer.get("confidence"),
            "need_human_review": bool(answer.get("need_human_review")),
            "grounding_passed": grounding_passed,
            "grounding_failures": grounding_failures,
            "parse_error": result["run_status"] == "parse_error",
            "provider_failure": False,
            "provider": provider,
        }
    except Exception as exc:
        return {
            "ok": False,
            "run_status": "provider_error",
            "failure_type": "provider_failure",
            "error": str(exc),
            "lead_score": None,
            "intent_level": None,
            "confidence": None,
            "need_human_review": None,
            "grounding_passed": False,
            "grounding_failures": [],
            "parse_error": False,
            "provider_failure": True,
            "provider": "error",
        }


async def run_sample(sample: dict, n: int, provider_override: str | None = None) -> list[dict]:
    results = []
    for i in range(n):
        r = await _run_once(sample["lead_text"], provider_override=provider_override)
        r["run"] = i + 1
        results.append(r)
    return results


# ── metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(name: str, runs: list[dict]) -> dict:
    total = len(runs)
    grounding_fails = sum(1 for r in runs if not r["grounding_passed"])
    human_reviews = sum(1 for r in runs if r.get("need_human_review"))
    parse_errors = sum(1 for r in runs if r.get("parse_error"))
    provider_failures = sum(1 for r in runs if r.get("provider_failure"))

    scores = [r["lead_score"] for r in runs if r.get("lead_score") is not None]
    score_mean = round(statistics.mean(scores), 1) if scores else None
    score_variance = round(statistics.stdev(scores), 2) if len(scores) >= 2 else None

    provider_counts: dict[str, int] = {}
    for r in runs:
        p = r.get("provider", "deepseek")
        provider_counts[p] = provider_counts.get(p, 0) + 1

    failure_type_counts: dict[str, int] = {}
    for r in runs:
        ft = r.get("failure_type")
        if ft:
            failure_type_counts[ft] = failure_type_counts.get(ft, 0) + 1

    return {
        "sample": name,
        "runs": total,
        "grounding_failure_rate": round(grounding_fails / total, 3),
        "human_review_rate": round(human_reviews / total, 3),
        "parse_error_rate": round(parse_errors / total, 3),
        "provider_failure_rate": round(provider_failures / total, 3),
        "score_mean": score_mean,
        "score_variance": score_variance,
        "intent_levels": [r.get("intent_level") for r in runs],
        "provider_counts": provider_counts,
        "failure_type_counts": failure_type_counts,
        "grounding_failure_samples": [
            r["grounding_failures"] for r in runs if not r["grounding_passed"]
        ],
    }


def aggregate(sample_metrics: list[dict], dataset_hash: str = "") -> dict:
    total_runs = sum(m["runs"] for m in sample_metrics)
    if total_runs == 0:
        return {}

    def weighted_avg(key: str) -> float:
        return round(
            sum(m[key] * m["runs"] for m in sample_metrics) / total_runs, 3
        )

    agg_providers: dict[str, int] = {}
    for m in sample_metrics:
        for p, cnt in m.get("provider_counts", {}).items():
            agg_providers[p] = agg_providers.get(p, 0) + cnt

    agg_failure_types: dict[str, int] = {}
    for m in sample_metrics:
        for ft, cnt in m.get("failure_type_counts", {}).items():
            agg_failure_types[ft] = agg_failure_types.get(ft, 0) + cnt

    return {
        "timestamp":             datetime.now(timezone.utc).isoformat(),
        "prompt_hashes":         dict(PROMPT_HASHES),
        "dataset_hash":          dataset_hash,
        "total_runs":            total_runs,
        "grounding_failure_rate": weighted_avg("grounding_failure_rate"),
        "human_review_rate":     weighted_avg("human_review_rate"),
        "parse_error_rate":      weighted_avg("parse_error_rate"),
        "provider_failure_rate": weighted_avg("provider_failure_rate"),
        "provider_stats":        agg_providers,
        "failure_type_breakdown": agg_failure_types,
        "samples":               sample_metrics,
    }


# ── report finalizer ─────────────────────────────────────────────────────────

def finalize_report(
    sample_metrics: list[dict],
    dataset_hash: str,
    eval_provider: str = "deepseek",
) -> dict:
    """Produce the complete eval report dict (testable without I/O or network calls).

    Adds the metadata fields that main() previously set inline, plus the
    actionability ranking derived from the failure type breakdown.
    """
    report = aggregate(sample_metrics, dataset_hash=dataset_hash)
    report["eval_provider"] = eval_provider
    report["eval_temperature"] = ANSWER_TEMPERATURE
    report["prompt_artifacts"] = {
        k: f"{v}.txt" for k, v in PROMPT_HASHES.items()
    }
    failure_clusters = [
        {"failure_type": ft, "categories": [], "count": cnt, "failure_reason": None}
        for ft, cnt in report.get("failure_type_breakdown", {}).items()
    ]
    report["actionability_ranking"] = compute_actionability_ranking(failure_clusters)
    return report


# ── main ──────────────────────────────────────────────────────────────────────

async def main(n_runs: int, out_path: Path, eval_provider: str = "deepseek") -> None:
    samples = load_samples()
    if not samples:
        print("No sample*.json files found in tests/")
        return

    provider_override = "groq" if eval_provider == "groq" else None
    if provider_override:
        print(f"[eval] provider override: {eval_provider} (passed per-call, no global mutation)\n")

    print(f"Eval harness — {len(samples)} samples × {n_runs} runs\n")

    all_metrics = []
    for sample in samples:
        print(f"  {sample['name']} ...", end=" ", flush=True)
        runs = await run_sample(sample, n_runs, provider_override=provider_override)
        m = compute_metrics(sample["name"], runs)
        all_metrics.append(m)

        score_str = (
            f"{m['score_mean']} ± {m['score_variance']}"
            if m["score_variance"] is not None
            else f"{m['score_mean']}"
        )
        print(
            f"score={score_str}  "
            f"grounding_fail={m['grounding_failure_rate']:.0%}  "
            f"human_review={m['human_review_rate']:.0%}"
        )

    dataset_hash = compute_dataset_hash()
    report = finalize_report(all_metrics, dataset_hash, eval_provider)

    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nAggregate ({report['total_runs']} total runs):")
    print(f"  grounding_failure_rate : {report['grounding_failure_rate']:.1%}")
    print(f"  human_review_rate      : {report['human_review_rate']:.1%}")
    print(f"  parse_error_rate       : {report['parse_error_rate']:.1%}")
    print(f"\nResults → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ai-growth-copilot eval harness")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                        help=f"runs per sample (default {DEFAULT_RUNS})")
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).parent / "eval_results.json",
                        help="output JSON path")
    parser.add_argument("--provider", choices=["deepseek", "groq"], default="deepseek",
                        help="force a specific LLM provider (groq = provider isolation test)")
    args = parser.parse_args()

    asyncio.run(main(args.runs, args.out, args.provider))
