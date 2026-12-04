import pytest

from quant_research_agents.crew_backend import run_crew
from quant_research_agents.crew_provider import gemini_factory


def test_live_path_requires_a_provider_and_valid_model(monkeypatch, tmp_path):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        gemini_factory("gemini-example")
    with pytest.raises(ValueError, match="model ID"):
        gemini_factory(None)
    with pytest.raises(ValueError, match="supplied"):
        run_crew("research", tmp_path, lambda role: object(), mode="live")
