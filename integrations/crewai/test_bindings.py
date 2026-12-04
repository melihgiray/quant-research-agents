import json

import pytest

from quant_research_agents.crew_tools import CrewSession
from quant_research_agents.models import ExperimentConfig, Plan
from quant_research_agents.operations import ResearchOperations


def session(path, decision="execute"):
    return CrewSession(
        ResearchOperations(path),
        Plan(
            decision=decision,
            config=ExperimentConfig(cost_bps=20),
            reason="Pilot",
            research_query="momentum costs",
        ),
    )


def test_crew_tools_enforce_prerequisites_and_plan(tmp_path):
    run = session(tmp_path)
    (search,), (history, execute) = run.bindings()
    config = run.plan.config.model_dump()
    assert json.loads(execute.run(**config))["status"] == "invalid_experiment"
    assert json.loads(search.run(query="momentum"))["documents"]
    assert json.loads(history.run(limit=3))["experiments"] == []
    assert json.loads(execute.run(**{**config, "cost_bps": 5}))["status"] == "invalid_experiment"
    assert json.loads(execute.run(**config))["experiment_id"] == run.state["experiment_id"]
    with pytest.raises(ValueError, match="refused"):
        session(tmp_path, "refuse").invoke("list_experiments", limit=1)
