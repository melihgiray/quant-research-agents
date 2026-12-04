from pathlib import Path

from quant_research_agents.crew_backend import run_crew
from quant_research_agents.crew_fixture import CrewFixture
from quant_research_agents.experiment import run_experiment
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.verification import verify_report


def test_scripted_crew_report_matches_canonical_twenty_bps_experiment(tmp_path):
    result = run_crew(
        "Compare at 20 bps",
        tmp_path,
        lambda role: CrewFixture(role, "higher-cost"),
        mode="scripted",
    )
    from quant_research_agents.case_scoring import score_case

    case = {
        "id": "higher-cost",
        "prompt": "Compare",
        "expected_status": "completed",
        "expected_config": {"cost_bps": 20},
    }
    assert score_case(case, result)["automated_pass"]
    expected = run_experiment(ExperimentConfig(cost_bps=20))
    assert result["experiment_id"] == expected["experiment_id"]
    from quant_research_agents.trajectory import matches_experiment, read_events

    assert matches_experiment(read_events(Path(result["trace"])), expected)
    assert verify_report(Path(result["json"]))["status"] == "verified"


def test_failed_crew_preserves_sanitized_metadata(tmp_path):
    import json

    import pytest

    def fail(role):
        raise RuntimeError("sensitive exception details")

    with pytest.raises(RuntimeError):
        run_crew("pilot", tmp_path, fail)
    path = next(tmp_path.rglob("run.json"))
    metadata = json.loads(path.read_text())
    assert metadata["status"] == "failed" and metadata["model_origin"] == "injected"
    assert metadata["provenance"]["packages"]["crewai"]
    assert "sensitive exception details" not in path.read_text()
