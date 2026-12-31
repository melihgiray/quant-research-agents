"""Descriptive evaluation summaries that preserve failures and missing usage."""

import math
from collections import Counter
from statistics import median


def _nonnegative(value, name):
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number or null")
    return value


def _compare_pairs(results: list[dict]) -> dict:
    """Match recorded attempts by case and trial regardless of execution order."""
    pairs = {}
    unkeyed = 0
    for entry in results:
        case, trial = entry.get("case_id"), entry.get("trial")
        if case is None or trial is None:
            unkeyed += 1
            continue
        if not isinstance(case, str) or type(trial) is not int or trial < 1:
            raise ValueError("pairing requires a case ID and positive trial number")
        architecture = entry["architecture"]
        if architecture not in {"single", "multi"} or type(entry.get("automated_pass")) is not bool:
            raise ValueError("each paired attempt needs a known architecture and pass flag")
        pair = pairs.setdefault((case, trial), {})
        if architecture in pair:
            raise ValueError("duplicate attempt for one case, trial and architecture")
        pair[architecture] = entry["automated_pass"]

    counts = {"both_passed": 0, "both_failed": 0, "single_only_passed": 0, "multi_only_passed": 0}
    unmatched = []
    for (case, trial), pair in sorted(pairs.items()):
        if len(pair) != 2:
            unmatched.append({"case_id": case, "trial": trial, "recorded": list(pair)})
        elif pair["single"] == pair["multi"]:
            counts["both_passed" if pair["single"] else "both_failed"] += 1
        else:
            counts["single_only_passed" if pair["single"] else "multi_only_passed"] += 1
    complete = sum(counts.values())
    return {
        "complete_pairs": complete,
        **counts,
        "pass_rate_delta_multi_minus_single": (
            counts["multi_only_passed"] - counts["single_only_passed"]
        )
        / complete
        if complete
        else None,
        "unmatched": unmatched,
        "attempts_missing_pair_keys": unkeyed,
    }


def summarize_evaluation(payload: dict) -> dict:
    if payload.get("mode") != "live":
        raise ValueError("agent quality summaries require a live evaluation artifact")
    results = payload["results"]
    groups = {}
    for architecture in sorted({r["architecture"] for r in results}):
        entries = [r for r in results if r["architecture"] == architecture]
        runs = [r["run"] for r in entries if r.get("run") is not None]
        if any(r.get("mode") != "live" for r in runs):
            raise ValueError(
                "cannot summarize scripted or unlabeled runs as live model evaluations"
            )
        if any(r.get("model_origin") in {"injected", "scripted"} for r in runs):
            raise ValueError("injected and scripted runs cannot enter a live comparison")
        durations = [
            value
            for r in runs
            if (value := _nonnegative(r.get("elapsed_seconds"), "elapsed_seconds")) is not None
        ]
        tokens = [
            value
            for r in runs
            if r.get("usage_observed")
            and (value := _nonnegative(r.get("total_tokens"), "total_tokens")) is not None
        ]
        costs = [
            value
            for r in runs
            if (value := _nonnegative(r.get("estimated_cost_usd"), "estimated_cost_usd"))
            is not None
        ]
        repairs = [
            value
            for r in runs
            if (value := _nonnegative(r.get("review_repair_attempts"), "review_repair_attempts"))
            is not None
        ]
        model_calls = [
            value
            for r in runs
            if (value := _nonnegative(r.get("model_calls"), "model_calls")) is not None
        ]
        mismatches = [
            value
            for r in runs
            if (value := _nonnegative(r.get("plan_mismatches"), "plan_mismatches")) is not None
        ]
        passed = sum(r.get("automated_pass") is True for r in entries)
        groups[architecture] = {
            "attempted": len(entries),
            "automated_passes": passed,
            "automated_pass_rate": passed / len(entries),
            "model_origins": dict(Counter(r.get("model_origin", "unknown") for r in runs)),
            "statuses": dict(
                Counter((r.get("run") or {}).get("status", "unrecorded") for r in entries)
            ),
            "models": sorted({r["model"] for r in runs if r.get("model")}),
            "latency_observations": len(durations),
            "median_seconds": median(durations) if durations else None,
            "p95_seconds": sorted(durations)[math.ceil(0.95 * len(durations)) - 1]
            if durations
            else None,
            "usage_observations": len(tokens),
            "usage_coverage": len(tokens) / len(entries),
            "observed_total_tokens": sum(tokens) if tokens else None,
            "cost_observations": len(costs),
            "observed_cost_usd": sum(costs) if costs else None,
            "model_call_observations": len(model_calls),
            "median_model_calls": median(model_calls) if model_calls else None,
            "plan_mismatch_observations": len(mismatches),
            "plan_mismatch_rate": sum(m > 0 for m in mismatches) / len(mismatches)
            if mismatches
            else None,
            "repair_observations": len(repairs),
            "repair_attempt_rate": sum(r > 0 for r in repairs) / len(repairs) if repairs else None,
        }
    return {
        "mode": "live",
        "evaluation_status": payload.get("status", "unknown"),
        "runtime_settings": payload.get("runtime_settings"),
        "recorded_attempts": len(results),
        "scheduled_runs": payload.get("scheduled_runs"),
        "architectures": groups,
        "paired_outcomes": _compare_pairs(results),
        "limits": "Descriptive development-set statistics, not evidence of superiority. All recorded failures remain in pass-rate denominators. Latency uses recorded durations, including failures; p95 is nearest-rank. Token/cost sums cover observed values only, never missing usage. Check model, source and runtime settings before comparison.",
    }
