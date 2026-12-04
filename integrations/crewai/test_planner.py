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
