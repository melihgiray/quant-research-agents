"""Bind CrewAI tool arguments to server-owned state for one research run."""

import json

from crewai.tools import tool

from .models import Plan
from .operations import ResearchOperations


class CrewSession:
    def __init__(self, service: ResearchOperations, plan: Plan):
        self.service = service
        self.state = {"plan": plan.model_dump()}
        self.plan = plan

    def invoke(self, name, **args):
        if self.plan.decision != "execute":
            raise ValueError("coordinator refused execution")
        operations = {
            "search_methodology": self.service.search_methodology,
            "list_experiments": self.service.list_experiments,
            "run_backtest": self.service.run_backtest,
        }
        return json.dumps(operations[name](**args, state=self.state), allow_nan=False)

    def bindings(self):
        @tool("search_methodology")
        def search(query: str) -> str:
            """Retrieve attributed research notes for the given methodology query."""
            return self.invoke("search_methodology", query=query)

        @tool("list_experiments")
        def history(limit: int) -> str:
            """Read 1 to 20 recent synthetic experiments from the SQL database."""
            return self.invoke("list_experiments", limit=limit)

        @tool("run_backtest")
        def execute(lookback: int, skip: int, rebalance: int, cost_bps: float) -> str:
            """Execute the synthetic backtest using exactly the coordinator's parameters."""
            return self.invoke(
                "run_backtest", lookback=lookback, skip=skip, rebalance=rebalance, cost_bps=cost_bps
            )

        return [search], [history, execute]
