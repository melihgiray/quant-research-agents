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


def classify_failure(entry: dict) -> str | None:
    """Name why an attempt failed, from its exception or its first failed check."""
    if entry.get("automated_pass") is True:
        return None
    failure = entry.get("failure") or (entry.get("run") or {}).get("failure")
    if failure:
        return failure["category"]
    checks = entry.get("checks") or {}
    run = entry.get("run") or {}
    calls = run.get("tool_calls") or []
    if (
        checks.get("expected_status") is False
        and run.get("status") == "refused"
        and calls
        and "run_backtest" not in calls
    ):
        # It accepted the request and started work, then stopped without the experiment.
        return "skipped_backtest"
    if checks.get("expected_status") is False or checks.get("no_execution") is False:
        return "wrong_decision"
    if checks.get("requested_configuration") is False:
        return "wrong_parameters"
    return "failed_check" if checks else "unrecorded"


def _compare_tasks(results: list[dict]) -> dict:
    """Compare per-task pass rates, because repeats of one task are not independent."""
    outcomes = {}
    for entry in results:
        if entry.get("case_id") is not None:
            task = outcomes.setdefault(entry["case_id"], {})
            task.setdefault(entry["architecture"], []).append(entry.get("automated_pass") is True)
    tasks = {
        case: {
            architecture: {"passed": sum(passes), "attempts": len(passes)}
            for architecture, passes in sorted(task.items())
        }
        for case, task in sorted(outcomes.items())
    }
    architectures = {}
    for architecture in ("single", "multi"):
        rates = [
            task[architecture]["passed"] / task[architecture]["attempts"]
            for task in tasks.values()
            if architecture in task
        ]
        architectures[architecture] = {
            "tasks": len(rates),
            "mean_task_pass_rate": sum(rates) / len(rates) if rates else None,
            "tasks_always_passed": sum(rate == 1 for rate in rates),
        }
    # Unequal attempts mean an interrupted run, so those tasks are not compared.
    comparable = [
        (task["single"]["passed"], task["multi"]["passed"])
        for task in tasks.values()
        if len(task) == 2 and task["single"]["attempts"] == task["multi"]["attempts"]
    ]
    single = sum(left > right for left, right in comparable)
    multi = sum(right > left for left, right in comparable)
    differing = single + multi
    tail = sum(math.comb(differing, k) for k in range(min(single, multi) + 1)) / 2**differing
    return {
        "tasks": tasks,
        "architectures": architectures,
        "comparable_tasks": len(comparable),
        "single_better": single,
        "multi_better": multi,
        "tied": len(comparable) - differing,
        "sign_test_p_two_sided": min(1.0, 2 * tail) if differing else None,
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
            "failure_categories": dict(
                Counter(category for r in entries if (category := classify_failure(r)))
            ),
            "restarted_attempts": sum(bool(r.get("restarts")) for r in entries),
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
        "model": payload.get("model"),
        "runtime_settings": payload.get("runtime_settings"),
        "recorded_attempts": len(results),
        "scheduled_runs": payload.get("scheduled_runs"),
        "architectures": groups,
        "paired_outcomes": _compare_pairs(results),
        "task_comparison": _compare_tasks(results),
        "limits": "Descriptive development-set statistics, not evidence of superiority. All recorded failures remain in pass-rate denominators. Latency uses recorded durations, including failures; p95 is nearest-rank. Token/cost sums cover observed values only, never missing usage. Check model, source and runtime settings before comparison.",
    }
