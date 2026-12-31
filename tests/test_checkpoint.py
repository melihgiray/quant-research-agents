import asyncio
import json
from pathlib import Path

import pytest

from quant_research_agents.demo_model import ScriptedDemoModel
from quant_research_agents.evaluation import score_case
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.runtime import run_research
from quant_research_agents.trajectory import read_events


@pytest.mark.parametrize("architecture", ["single", "multi"])
@pytest.mark.parametrize("case_id", ["higher-cost", "real-data-required"])
def test_offline_pilot_uses_real_tools_and_scores_handoffs(tmp_path, architecture, case_id):
    cases = json.loads((Path(__file__).resolve().parents[1] / "evals/cases.json").read_text())
    case = next(c for c in cases if c["id"] == case_id)
    refusal = case["expected_status"] == "refused"

    def fixture(role):
        return ScriptedDemoModel(role=role, refuse=refusal, config=ExperimentConfig(cost_bps=20))

    result = asyncio.run(
        run_research(case["prompt"], tmp_path, architecture, model_factory=fixture)
    )
    assert result["model_origin"] == "injected"
    assert score_case(case, result)["automated_pass"]
    trace = list(read_events(Path(result["trace"])))
    assert trace
    if refusal:
        assert not any(event["calls"] for event in trace)
        assert not (tmp_path / "experiments.sqlite3").exists()
        assert not list(tmp_path.rglob("report.json"))
    else:
        tools = ["search_methodology", "list_experiments", "run_backtest"]
        assert result["tool_calls"] == (["record_plan"] if architecture == "single" else []) + tools
        assert not score_case(case, {**result, "experiment_id": "unrelated"})["automated_pass"]
