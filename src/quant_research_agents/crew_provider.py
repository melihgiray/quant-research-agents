"""Native CrewAI Gemini client, loaded only for explicit provider runs."""

import os
import re

from crewai.llms.providers.gemini.completion import GeminiCompletion


def gemini_factory(model_name):
    if not isinstance(model_name, str) or not re.fullmatch(r"gemini-[A-Za-z0-9.-]+", model_name):
        raise ValueError("supply a Gemini model ID beginning with gemini-")
    key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("set GOOGLE_API_KEY or GEMINI_API_KEY for CrewAI provider execution")

    def factory(role):
        return GeminiCompletion(model=model_name, api_key=key, temperature=0)

    return factory
