import pytest

from quant_research_agents.data import demo_prices
from quant_research_agents.dataset_registry import DatasetRegistry
from quant_research_agents.store import ExperimentStore
from quant_research_agents.sweeps import run_sweep


def test_sensitivity_keeps_all_configurations_and_flags_windows(tmp_path):
    source = tmp_path / "prices.csv"
    demo_prices().to_csv(source, index_label="date")
    record = DatasetRegistry(tmp_path).register(
        source,
        {
            "name": "fixture",
            "source": "generator",
            "license": "MIT",
            "adjustment": "unknown",
            "synthetic": True,
        },
    )
    configs = [{"cost_bps": 0}, {"cost_bps": 20}, {"lookback": 504}]
    study = run_sweep(tmp_path, record["dataset_id"], configs)
    assert len(study["experiments"]) == 3
    assert study["common_scoring_window"] is False
    assert (
        study["experiments"][0]["metrics"]["baseline"]["annual_return"]
        > study["experiments"][1]["metrics"]["baseline"]["annual_return"]
    )
    assert len(ExperimentStore(tmp_path).recent()) == 3
    assert "best" not in study


@pytest.mark.parametrize("configs", [[], [{}] * 21, [{}, {}], [{"cost_bps": -1}]])
def test_invalid_sweep_creates_no_database(tmp_path, configs):
    with pytest.raises(ValueError):
        run_sweep(tmp_path, "not-a-dataset", configs)
    assert not (tmp_path / "experiments.sqlite3").exists()
