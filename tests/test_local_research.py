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
