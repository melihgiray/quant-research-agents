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
    expected = run_experiment(ExperimentConfig(cost_bps=20))
    assert result["experiment_id"] == expected["experiment_id"]
    assert verify_report(Path(result["json"]))["status"] == "verified"
