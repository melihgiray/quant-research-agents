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


def test_bad_crew_claim_gets_one_tool_free_correction(tmp_path):
    import json

    class Wrong(CrewFixture):
        def call(self, messages, **kwargs):
            raw = super().call(messages, **kwargs)
            review = json.loads(raw)
            review["claims"][0]["value"] += 1
            return json.dumps(review)

    def model(role):
        cls = Wrong if role == "reviewer" else CrewFixture
        return cls(role, "higher-cost")

    result = run_crew("higher costs", tmp_path, model)
    assert result["review_repair_attempts"] == 1
    assert result["tool_calls"].count("run_backtest") == 1
    assert verify_report(Path(result["json"]))["status"] == "verified"


def test_exhausted_crew_correction_preserves_failure_without_report(tmp_path):
    import json

    import pytest

    from quant_research_agents.reporting import ReviewValidationError

    class Wrong(CrewFixture):
        def call(self, messages, **kwargs):
            raw = super().call(messages, **kwargs)
            if self.role_name in {"reviewer", "review_repair"}:
                review = json.loads(raw)
                review["citations"] = ["unretrieved-note"]
                return json.dumps(review)
            return raw

    with pytest.raises(ReviewValidationError):
        run_crew("higher costs", tmp_path, lambda role: Wrong(role, "higher-cost"))
    assert not list(tmp_path.rglob("report.json"))
    assert json.loads(next(tmp_path.rglob("run.json")).read_text())["review_repair_attempts"] == 1


def test_crew_retrieves_custom_evidence_and_verifies_report(tmp_path):
    import json

    from quant_research_agents.retrieval import EvidenceIndex

    index = EvidenceIndex(
        [
            {
                "id": "fee-note",
                "title": "Trading fees",
                "source_url": "local://docs/fee",
                "text": "Momentum trades incur costs.",
            }
        ]
    )
    result = run_crew(
        "Compare at 20 bps",
        tmp_path,
        lambda role: CrewFixture(role, "higher-cost"),
        mode="scripted",
        evidence_index=index,
    )
    assert result["provenance"]["corpus_sha256"] == index.corpus_sha256
    path = Path(result["json"])
    assert json.loads(path.read_text())["review"]["citations"] == ["fee-note"]
    assert verify_report(path, index)["status"] == "verified"
