"""Both architectures get the same guard and the same chance to stop early.

Every model turn here is scripted. These tests establish control flow only; they
say nothing about how often a live model drifts from its plan or refuses correctly.
"""

import asyncio
import json
from pathlib import Path

import pytest

from quant_research_agents.demo_model import ScriptedDemoModel
from quant_research_agents.models import RunLimits
from quant_research_agents.runtime import DEFAULT_REQUEST, run_research
from quant_research_agents.trajectory import read_events

ARCHITECTURES = pytest.mark.parametrize("architecture", ["single", "multi"])


@pytest.fixture(autouse=True)
def local_database(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)


def run(workspace, architecture, factory, **limits):
    return asyncio.run(
        run_research(
            DEFAULT_REQUEST,
            workspace,
            architecture,
            model_factory=factory,
            limits=RunLimits(**limits),
        )
    )


def drifting_factory(retry):
    """Plan 5 bps, then ask run_backtest for 50. Optionally correct on the next turn."""

    class DriftingModel(ScriptedDemoModel):
        async def generate_content_async(self, llm_request, stream=False):
            async for response in super().generate_content_async(llm_request, stream):
                call = response.content.parts[0].function_call
                if call and call.name == "run_backtest" and not drifted:
                    drifted.append(self.role)
                    call.args = {**call.args, "cost_bps": 50}
                    if retry:
                        self._step -= 1
                yield response

    drifted = []
    return lambda role: DriftingModel(role=role)


def backtest_statuses(result):
    return [
        response["response"]["status"]
        for event in read_events(Path(result["trace"]))
        for response in event["responses"]
        if response["name"] == "run_backtest"
    ]


@ARCHITECTURES
def test_guard_rejects_drift_from_the_plan_in_both_architectures(tmp_path, architecture):
    result = run(tmp_path, architecture, drifting_factory(retry=True))
    assert backtest_statuses(result) == ["invalid_experiment", "ok"]
    assert result["plan_mismatches"] == 1
    assert result["runtime_settings"]["plan_guard"] is True
    report = json.loads(Path(result["json"]).read_text())
    assert report["experiment"]["manifest"]["config"]["cost_bps"] == 5


@ARCHITECTURES
def test_guard_ablation_lets_drift_through_and_records_it(tmp_path, architecture):
    result = run(tmp_path, architecture, drifting_factory(retry=False), plan_guard=False)
    assert backtest_statuses(result) == ["ok"]
    assert result["plan_mismatches"] == 1
    assert result["runtime_settings"]["plan_guard"] is False
    report = json.loads(Path(result["json"]).read_text())
    assert report["experiment"]["manifest"]["config"]["cost_bps"] == 50


@ARCHITECTURES
def test_refusal_costs_one_model_call_in_both_architectures(tmp_path, architecture):
    roles = []

    class RefusingModel(ScriptedDemoModel):
        async def generate_content_async(self, llm_request, stream=False):
            roles.append(self.role)
            async for response in super().generate_content_async(llm_request, stream):
                yield response

    result = run(tmp_path, architecture, lambda role: RefusingModel(role=role, refuse=True))
    assert result["status"] == "refused"
    assert "market prices are unavailable" in result["reason"]
    assert result["model_calls"] == 1
    assert roles == [{"single": "single_analyst", "multi": "coordinator"}[architecture]]
    assert result["tool_calls"] == []
    assert not (tmp_path / "experiments.sqlite3").exists()
