import json

from quant_research_agents.data import demo_prices
from quant_research_agents.dataset_registry import DatasetRegistry
from quant_research_agents.local_research import save_registered
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.store import ExperimentStore


def test_explicit_imported_experiment_binds_provenance_and_reuses_identity(tmp_path):
    source = tmp_path / "input.csv"
    demo_prices().to_csv(source, index_label="date")
    metadata = {
        "name": "local",
        "source": "test generator",
        "license": "MIT",
        "adjustment": "unknown",
        "synthetic": True,
    }
    registry = DatasetRegistry(tmp_path)
    record = registry.register(source, metadata)
    outcome = save_registered(tmp_path, record["dataset_id"], ExperimentConfig())
    saved = ExperimentStore(tmp_path).get(outcome["experiment_id"])
    assert saved["manifest"]["dataset_provenance"] == record
    assert saved["manifest"]["synthetic"] is True
    assert json.loads(open(outcome["json"]).read()) == saved
    assert (
        save_registered(tmp_path, record["dataset_id"], ExperimentConfig())["experiment_id"]
        == outcome["experiment_id"]
    )
    changed = registry.register(source, {**metadata, "source": "another declaration"})
    second = save_registered(tmp_path, changed["dataset_id"], ExperimentConfig())
    assert second["experiment_id"] != outcome["experiment_id"]


def test_imported_replay_detects_coherent_fabrication(tmp_path):
    import pandas as pd
    import pytest

    from quant_research_agents.experiment import compute_metrics
    from quant_research_agents.integrity import validate_result
    from quant_research_agents.local_research import run_registered
    from quant_research_agents.verification import replay_experiment

    source = tmp_path / "input.csv"
    demo_prices().to_csv(source, index_label="date")
    registry = DatasetRegistry(tmp_path)
    record = registry.register(
        source,
        {
            "name": "local",
            "source": "fixture",
            "license": "MIT",
            "adjustment": "unknown",
            "synthetic": True,
        },
    )
    result = run_registered(registry, record["dataset_id"], ExperimentConfig())
    assert replay_experiment(result, tmp_path)["status"] == "verified"
    result["series"]["baseline"][0]["net"] += 0.01
    result["series"]["baseline"][0]["gross"] += 0.01
    result["metrics"]["baseline"] = compute_metrics(
        pd.Series([row["net"] for row in result["series"]["baseline"]])
    )
    validate_result(result)
    with pytest.raises(ValueError, match="fresh replay"):
        replay_experiment(result, tmp_path)


def test_agent_history_excludes_imported_metadata_before_applying_limit(tmp_path):
    from types import SimpleNamespace

    from quant_research_agents.experiment import run_experiment
    from quant_research_agents.tools import ResearchTools

    store = ExperimentStore(tmp_path)
    fixture = run_experiment(ExperimentConfig())
    store.save(fixture)
    path = tmp_path / "private.csv"
    demo_prices().to_csv(path, index_label="date")
    record = DatasetRegistry(tmp_path).register(
        path,
        {
            "name": "private",
            "source": "private provenance",
            "license": "private",
            "adjustment": "unknown",
            "synthetic": True,
        },
    )
    imported = save_registered(tmp_path, record["dataset_id"], ExperimentConfig())
    assert store.recent(1)[0]["experiment_id"] == imported["experiment_id"]
    context = SimpleNamespace(state={})
    history = ResearchTools(tmp_path, plan_guard=False).list_experiments(1, context)
    assert [r["experiment_id"] for r in history["experiments"]] == [fixture["experiment_id"]]
    assert context.state["history_checked"]
