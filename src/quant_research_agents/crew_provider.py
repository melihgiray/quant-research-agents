"""Native CrewAI Gemini client, loaded only for explicit provider runs."""

import os
import re
from threading import Lock

from crewai.llms.providers.gemini.completion import GeminiCompletion


class ModelCallBudget:
    """Count model invocations across all agents and conversion retries."""

    def __init__(self, limit):
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("model call limit must be an integer from 1 to 64")
        self.limit = limit
        self.used = 0
        self.lock = Lock()

    def charge(self):
        with self.lock:
            if self.used >= self.limit:
                raise RuntimeError("CrewAI model call allowance exhausted")
            self.used += 1


def gemini_factory(model_name, budget=None):
    if not isinstance(model_name, str) or not re.fullmatch(r"gemini-[A-Za-z0-9.-]+", model_name):
        raise ValueError("supply a Gemini model ID beginning with gemini-")
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("set GOOGLE_API_KEY or GEMINI_API_KEY for CrewAI provider execution")

    budget = budget if budget is not None else ModelCallBudget(16)

    class BoundedGemini(GeminiCompletion):
        def call(self, *args, **kwargs):
            budget.charge()
            return super().call(*args, **kwargs)

        async def acall(self, *args, **kwargs):
            budget.charge()
            return await super().acall(*args, **kwargs)

    def factory(role):
        return BoundedGemini(model=model_name, api_key=key, temperature=0)

    return factory
