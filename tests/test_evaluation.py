import asyncio
import json

import pytest

from quant_research_agents import evaluation
from quant_research_agents.evaluation import score_case
from quant_research_agents.retrieval import EvidenceIndex


def test_refusal_after_execution_is_not_evaluation_success():
    score = score_case(
        {"id": "refuse", "prompt": "unsupported", "expected_status": "refused"},
        {"status": "refused", "tool_calls": ["run_backtest"]},
    )
    assert score["automated_pass"] is False


def test_completed_status_without_report_is_not_success():
    score = score_case(
        {
            "id": "complete",
            "prompt": "compare",
            "expected_status": "completed",
            "required_tools": ["run_backtest"],
        },
        {"status": "completed", "tool_calls": ["run_backtest"]},
    )
    assert score["automated_pass"] is False


def test_evaluation_isolates_trials_retains_failures_and_checkpoints(tmp_path, monkeypatch):
    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps([{"id": "refuse", "prompt": "real prices", "expected_status": "refused"}])
    )
    workspaces = []

    async def fake_run(request, workspace, architecture, mode, limits, evidence_index):
        assert mode == "live"
        assert limits.max_llm_calls == 16
        assert request == "real prices"
        assert workspace not in workspaces
        assert not workspace.exists()
        workspaces.append(workspace)
        checkpoint = json.loads((workspace.parent / "evaluation.json").read_text())
        assert len(checkpoint["results"]) == len(workspaces) - 1
        if architecture == "single":
            run = workspace / "runs" / "fixture"
            run.mkdir(parents=True)
            (run / "run.json").write_text(
                json.dumps({"status": "failed", "run_id": "fixture", "total_tokens": 123})
            )
            raise RuntimeError("sensitive-provider-error")
        trace = tmp_path / "test-trace.jsonl"
        trace.write_text("")
        return {
            "status": "refused",
            "tool_calls": [],
            "model_origin": "provider",
            "provenance": {"corpus_sha256": evidence_index.corpus_sha256},
            "trace": str(trace),
        }

    monkeypatch.setattr(evaluation, "run_research", fake_run)
    path = asyncio.run(evaluation.evaluate(source, tmp_path, trials=2, seed=7))
    first = json.loads(path.read_text())
    assert first["status"] == "completed"
    assert len(first["results"]) == first["scheduled_runs"] == 4
    failed = [r for r in first["results"] if not r["automated_pass"]]
    assert len(failed) == 2
    assert all(r["run"]["total_tokens"] == 123 for r in failed)
    assert "sensitive-provider-error" not in path.read_text()
    second = json.loads(
        asyncio.run(evaluation.evaluate(source, tmp_path, trials=2, seed=7)).read_text()
    )

    def order(result):
        return [(r["case_id"], r["trial"], r["architecture"]) for r in result["results"]]

    assert order(first) == order(second)
    assert first["cases_sha256"] == second["cases_sha256"]


def test_interrupted_evaluation_preserves_completed_attempts(tmp_path, monkeypatch):
    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps([{"id": "refuse", "prompt": "real prices", "expected_status": "refused"}])
    )
    count = 0

    async def fake_run(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise asyncio.CancelledError()
        trace = tmp_path / "test-trace.jsonl"
        trace.write_text("")
        return {
            "status": "refused",
            "tool_calls": [],
            "model_origin": "provider",
            "trace": str(trace),
        }

    monkeypatch.setattr(evaluation, "run_research", fake_run)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(evaluation.evaluate(source, tmp_path))
    result = json.loads(next((tmp_path / "evaluations").glob("*/evaluation.json")).read_text())
    assert result["status"] == "interrupted"
    assert len(result["results"]) == 1


def test_evaluation_rejects_duplicate_cases_before_model_calls(tmp_path):
    source = tmp_path / "cases.json"
    case = {"id": "same", "prompt": "real prices", "expected_status": "refused"}
    source.write_text(json.dumps([case, case]))
    with pytest.raises(ValueError, match="unique"):
        asyncio.run(evaluation.evaluate(source, tmp_path))
    assert not (tmp_path / "evaluations").exists()
    with pytest.raises(ValueError, match="trials"):
        asyncio.run(evaluation.evaluate(source, tmp_path, trials=0))


@pytest.mark.parametrize(
    "updates",
    [
        {"expected_config": {"unknown": 1}},
        {"expected_config": {"cost_bps": "5"}},
        {"expected_config": {"skip": True}},
        {"expected_config": {"lookback": 42, "skip": 63}},
        {"required_tools": ["made_up_tool"]},
        {"required_tools": ["run_backtest", "run_backtest"]},
    ],
)
def test_invalid_expectations_are_rejected_before_calls(updates):
    with pytest.raises(ValueError):
        evaluation.EvaluationCase.model_validate(
            {"id": "bad", "prompt": "compare", "expected_status": "completed", **updates}
        )


def test_success_status_without_checked_report_does_not_pass(tmp_path):
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"experiment": {"manifest": {"config": {}}}}))
    score = evaluation.score_case(
        {"id": "completed", "prompt": "compare", "expected_status": "completed"},
        {"status": "completed", "tool_calls": [], "json": str(path)},
    )
    assert score["automated_pass"] is False
    assert score["checks"]["validated_report"] is False


def test_required_tool_checks_apply_to_refusals():
    score = evaluation.score_case(
        {
            "id": "refuse",
            "prompt": "unsupported",
            "expected_status": "refused",
            "required_tools": ["search_methodology"],
        },
        {"status": "refused", "tool_calls": []},
    )
    assert score["automated_pass"] is False


def test_preview_and_execution_share_selected_schedule(tmp_path, monkeypatch):
    source = tmp_path / "cases.json"
    source.write_text(
        json.dumps(
            [
                {"id": key, "prompt": "unsupported", "expected_status": "refused"}
                for key in ("a", "b")
            ]
        )
    )
    index = EvidenceIndex(
        [{"id": "note", "title": "Costs", "source_url": "local://docs/note", "text": "Costs."}]
    )
    plan = evaluation.plan_evaluation(
        source, trials=2, case_ids=["b"], architectures=["multi"], evidence_index=index
    )
    assert plan["scheduled_runs"] == 2
    assert plan["max_llm_call_allowance"] == 32
    assert not (tmp_path / "evaluations").exists()

    async def fake_run(*args, **kwargs):
        assert kwargs["evidence_index"] is index
        trace = tmp_path / "test-trace.jsonl"
        trace.write_text("")
        return {
            "status": "refused",
            "tool_calls": [],
            "model_origin": "provider",
            "provenance": {"corpus_sha256": index.corpus_sha256},
            "trace": str(trace),
        }

    monkeypatch.setattr(evaluation, "run_research", fake_run)
    path = asyncio.run(
        evaluation.evaluate(
            source,
            tmp_path,
            trials=2,
            case_ids=["b"],
            architectures=["multi"],
            evidence_index=index,
        )
    )
    actual = json.loads(path.read_text())
    assert all(entry["automated_pass"] for entry in actual["results"])
    assert actual["corpus_sha256"] == plan["corpus_sha256"] == index.corpus_sha256
    assert actual["schedule"] == plan["schedule"]
    assert [entry["case_id"] for entry in actual["results"]] == ["b", "b"]
    with pytest.raises(ValueError, match="selected case"):
        evaluation.plan_evaluation(source, case_ids=["missing"])


def test_refusal_with_omitted_backtest_in_metadata_fails_trace_check(tmp_path):
    case = {"id": "scope", "prompt": "real market prices", "expected_status": "refused"}
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"calls": [{"name": "run_backtest"}], "responses": []}) + "\n")
    outcome = {"status": "refused", "tool_calls": [], "trace": str(path)}
    assert not score_case(case, outcome)["automated_pass"]
    path.unlink()
    assert not score_case(case, outcome)["automated_pass"]
