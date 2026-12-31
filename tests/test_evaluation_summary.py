import pytest

from quant_research_agents.evaluation_summary import summarize_evaluation


def test_summary_counts_failures_without_zero_filling_usage():
    result = summarize_evaluation(
        {
            "mode": "live",
            "status": "interrupted",
            "scheduled_runs": 8,
            "runtime_settings": {"plan_guard": False},
            "results": [
                {
                    "architecture": "multi",
                    "automated_pass": True,
                    "run": {
                        "mode": "live",
                        "status": "completed",
                        "elapsed_seconds": 2,
                        "usage_observed": True,
                        "total_tokens": 100,
                        "model_calls": 7,
                        "plan_mismatches": 1,
                        "review_repair_attempts": 1,
                    },
                },
                {
                    "architecture": "multi",
                    "automated_pass": False,
                    "run": {
                        "mode": "live",
                        "status": "failed",
                        "elapsed_seconds": 10,
                        "usage_observed": False,
                        "total_tokens": None,
                        "review_repair_attempts": 0,
                    },
                },
                {"architecture": "multi", "automated_pass": False, "run": None},
            ],
        }
    )
    group = result["architectures"]["multi"]
    assert group["automated_pass_rate"] == pytest.approx(1 / 3)
    assert group["median_seconds"] == 6
    assert group["p95_seconds"] == 10
    assert group["observed_total_tokens"] == 100
    assert group["usage_coverage"] == pytest.approx(1 / 3)
    assert group["observed_cost_usd"] is None
    assert group["repair_attempt_rate"] == 0.5
    assert group["median_model_calls"] == 7
    assert group["model_call_observations"] == 1
    assert group["plan_mismatch_rate"] == 1
    assert result["runtime_settings"] == {"plan_guard": False}
    assert result["evaluation_status"] == "interrupted"


def test_summary_rejects_scripted_results_in_live_envelope():
    with pytest.raises(ValueError, match="scripted"):
        summarize_evaluation(
            {"mode": "live", "results": [{"architecture": "single", "run": {"mode": "scripted"}}]}
        )


def test_empty_evaluation_has_no_invented_scores():
    assert summarize_evaluation({"mode": "live", "results": []})["architectures"] == {}


def test_pairs_match_by_case_and_trial_and_retain_failed_and_partial_attempts():
    def entry(case, trial, architecture, passed):
        return {
            "case_id": case,
            "trial": trial,
            "architecture": architecture,
            "automated_pass": passed,
            "run": None,
        }

    entries = [
        entry("a", 2, "multi", True),
        entry("b", 1, "single", True),
        entry("a", 1, "single", False),
        entry("a", 2, "single", True),
        entry("a", 1, "multi", True),
    ]
    pairs = summarize_evaluation({"mode": "live", "results": entries})["paired_outcomes"]
    assert pairs["both_passed"] == pairs["multi_only_passed"] == 1
    assert pairs["complete_pairs"] == 2
    assert pairs["pass_rate_delta_multi_minus_single"] == 0.5
    assert pairs["unmatched"] == [{"case_id": "b", "trial": 1, "recorded": ["single"]}]
    with pytest.raises(ValueError, match="duplicate attempt"):
        summarize_evaluation({"mode": "live", "results": [*entries, entries[0]]})


def test_tasks_are_compared_once_however_many_times_they_repeat():
    def entries(case, architecture, passes):
        return [
            {
                "case_id": case,
                "trial": trial,
                "architecture": architecture,
                "automated_pass": passed,
                "run": None,
            }
            for trial, passed in enumerate(passes, 1)
        ]

    results = []
    for number in range(6):
        results += entries(f"t{number}", "single", [True, True, True])
        results += entries(f"t{number}", "multi", [True, False, False])
    results += entries("tie", "single", [True]) + entries("tie", "multi", [True])
    results += entries("partial", "single", [True, True]) + entries("partial", "multi", [True])
    comparison = summarize_evaluation({"mode": "live", "results": results})["task_comparison"]
    assert comparison["single_better"] == 6 and comparison["multi_better"] == 0
    assert comparison["tied"] == 1 and comparison["comparable_tasks"] == 7
    assert comparison["sign_test_p_two_sided"] == pytest.approx(0.03125)
    assert comparison["architectures"]["multi"]["tasks_always_passed"] == 2


def test_failure_categories_separate_provider_errors_from_agent_errors():
    def entry(**fields):
        return {"architecture": "multi", "automated_pass": False, "run": None, **fields}

    results = [
        entry(failure={"category": "provider", "status_code": 429}),
        entry(checks={"expected_status": False, "requested_configuration": False}),
        entry(checks={"expected_status": True, "requested_configuration": False}),
        entry(checks={"expected_status": True, "required_tools": False}),
    ]
    group = summarize_evaluation({"mode": "live", "results": results})["architectures"]["multi"]
    assert group["failure_categories"] == {
        "provider": 1,
        "wrong_decision": 1,
        "wrong_parameters": 1,
        "failed_check": 1,
    }
