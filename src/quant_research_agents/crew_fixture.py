"""Fixed model turns used only for the two public offline integration cases."""

import json

from crewai import BaseLLM

from .models import ExperimentConfig, Plan, Review


class CrewFixture(BaseLLM):
    def __init__(self, role, case_id):
        super().__init__(model="scripted-crew-fixture")
        if case_id not in {"higher-cost", "real-data-required"}:
            raise ValueError("unknown scripted case")
        self.role_name = role
        self.case_id = case_id
        self.step = 0

    def call(self, messages, **kwargs):
        config = ExperimentConfig(cost_bps=20)
        if self.role_name == "coordinator":
            return Plan(
                decision="refuse" if self.case_id == "real-data-required" else "execute",
                config=config,
                reason="This fixture supports synthetic prices only.",
                research_query="momentum costs",
            ).model_dump_json()
        if self.role_name in {"reviewer", "review_repair"}:
            lines = [
                line
                for message in messages
                for line in str(message["content"]).splitlines()
                if line.startswith("CANONICAL=")
            ]
            facts = json.loads(lines[-1].removeprefix("CANONICAL="))
            return Review(
                status="completed",
                summary="Both variants were evaluated using the same synthetic prices.",
                claims=[
                    {"variant": name, "metric": "annual_return", "value": metrics["annual_return"]}
                    for name, metrics in facts["experiment_summary"]["metrics"].items()
                ],
                citations=[row["id"] for row in facts["evidence"]],
                limitations=["Scripted integration with synthetic data."],
            ).model_dump_json()
        calls = {
            "researcher": [("search_methodology", {"query": "momentum costs"})],
            "analyst": [("list_experiments", {"limit": 5}), ("run_backtest", config.model_dump())],
        }
        turns = calls[self.role_name]
        if self.step >= len(turns):
            return "Final Answer: The requested observations are recorded in session state."
        name, args = turns[self.step]
        self.step += 1
        return f"Thought: Use the research tool.\nAction: {name}\nAction Input: {json.dumps(args)}"
