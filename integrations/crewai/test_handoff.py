import json

from crewai import BaseLLM

from quant_research_agents.crew_backend import execute_plan
from quant_research_agents.crew_tools import CrewSession
from quant_research_agents.models import ExperimentConfig, Plan
from quant_research_agents.operations import ResearchOperations


class ToolTurns(BaseLLM):
    def __init__(self, calls):
        super().__init__(model="fixture")
        self.calls = iter(calls)

    def call(self, messages, **kwargs):
        action = next(self.calls, None)
        if action is None:
            return "Final Answer: Tool results recorded."
        name, args = action
        return f"Thought: Use the assigned research tool.\nAction: {name}\nAction Input: {json.dumps(args)}"


def test_sequential_crew_executes_real_tools(tmp_path):
    config = ExperimentConfig(cost_bps=20)
    plan = Plan(decision="execute", reason="Fixture", config=config, research_query="momentum")
    session = CrewSession(ResearchOperations(tmp_path), plan)

    def model(role):
        calls = (
            [("search_methodology", {"query": "momentum"})]
            if role == "researcher"
            else [("list_experiments", {"limit": 5}), ("run_backtest", config.model_dump())]
        )
        return ToolTurns(calls)

    output = execute_plan(session, model)
    assert (
        session.service.store.get(output["experiment_id"])["manifest"]["config"]
        == config.model_dump()
    )
