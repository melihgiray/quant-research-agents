import pytest
from crewai import BaseLLM

from quant_research_agents.crew_backend import plan_request
from quant_research_agents.models import ExperimentConfig, Plan


class PlanFixture(BaseLLM):
    def __init__(self, decision):
        super().__init__(model="crew-plan-fixture")
        self.decision = decision

    def call(self, messages, **kwargs):
        return Plan(
            decision=self.decision,
            reason="Fixed integration case",
            research_query="momentum costs",
            config=ExperimentConfig(cost_bps=20),
        ).model_dump_json()


@pytest.mark.parametrize("decision", ["execute", "refuse"])
def test_crew_returns_typed_decision(decision):
    plan = plan_request("Fixture request", PlanFixture(decision))
    assert plan.decision == decision
    assert plan.config.cost_bps == 20


def test_refusal_stops_before_allocating_execution_tools(tmp_path):
    from quant_research_agents.crew_backend import run_crew

    roles = []

    def factory(role):
        roles.append(role)
        return PlanFixture("refuse")

    outcome = run_crew("Use real prices", tmp_path, factory)
    assert outcome["status"] == "refused"
    assert roles == ["coordinator"]
    assert not (tmp_path / "experiments.sqlite3").exists()
