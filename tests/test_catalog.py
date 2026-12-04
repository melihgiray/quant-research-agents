import json
from pathlib import Path

from quant_research_agents.catalog import AGENT_CASES, RETRIEVAL_CASES, pilot_cases


def test_distribution_cases_match_public_files_independently_of_cwd(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    for asset in (AGENT_CASES, RETRIEVAL_CASES):
        assert json.loads(asset.read_text()) == json.loads(
            (root / "evals" / asset.name).read_text()
        )
    assert len(pilot_cases()) == 2
