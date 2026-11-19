from copy import deepcopy

import pytest

from quant_research_agents.experiment import run_experiment
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.store import ExperimentStore


def test_save_is_idempotent_but_conflicting_content_is_rejected(tmp_path):
    store = ExperimentStore(tmp_path)
    result = run_experiment(ExperimentConfig())
    store.save(result)
    store.save(deepcopy(result))
    changed = deepcopy(result)
    changed["limitations"].append("Different content under the same identity")
    with pytest.raises(ValueError, match="different content"):
        store.save(changed)
    assert store.get(result["experiment_id"]) == result
    assert len(store.recent()) == 1


def test_invalid_write_leaves_no_record_and_corrupt_read_fails(tmp_path):
    store = ExperimentStore(tmp_path)
    result = run_experiment(ExperimentConfig())
    result["experiment_id"] = "0" * 20
    with pytest.raises(ValueError, match="identity"):
        store.save(result)
    assert store.recent() == []
    with store.connect() as conn:
        conn.execute("INSERT INTO experiments VALUES (?, ?, ?)", ("bad", "now", "{}"))
    with pytest.raises(ValueError):
        store.get("bad")
