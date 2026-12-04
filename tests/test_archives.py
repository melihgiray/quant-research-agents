import json
from copy import deepcopy

import pytest

from quant_research_agents.archives import export_archive, import_archive
from quant_research_agents.artifacts import write_json
from quant_research_agents.experiment import run_experiment
from quant_research_agents.models import ExperimentConfig
from quant_research_agents.store import ExperimentStore


def test_archive_roundtrip_and_idempotent_import(tmp_path):
    source, target = ExperimentStore(tmp_path / "source"), ExperimentStore(tmp_path / "target")
    result = run_experiment(ExperimentConfig())
    source.save(result)
    path = tmp_path / "archive.json"
    export_archive(source, path)
    assert import_archive(target, path)["experiments"] == 1
    import_archive(target, path)
    assert target.snapshot() == [result]
    payload = json.loads(path.read_text())
    payload["experiments"][0]["limitations"].append("tampered")
    write_json(path, payload)
    with pytest.raises(ValueError, match="fingerprint"):
        import_archive(target, path)


def test_batch_rolls_back_earlier_insert_on_late_conflict(tmp_path):
    store = ExperimentStore(tmp_path)
    existing = run_experiment(ExperimentConfig())
    new = run_experiment(ExperimentConfig(cost_bps=20))
    store.save(existing)
    conflict = deepcopy(existing)
    conflict["limitations"].append("different")
    with pytest.raises(ValueError, match="different content"):
        store.save_many([new, conflict])
    assert store.get(new["experiment_id"]) is None


def test_invalid_json_does_not_clobber_previous_artifact(tmp_path):
    path = tmp_path / "state.json"
    write_json(path, {"valid": True})
    with pytest.raises(ValueError):
        write_json(path, {"value": float("nan")})
    assert json.loads(path.read_text()) == {"valid": True}
    assert list(tmp_path.glob(".pending-*")) == []


def test_oversize_export_preserves_file_and_refuses_database_as_destination(tmp_path, monkeypatch):
    from quant_research_agents import archives

    store = ExperimentStore(tmp_path)
    result = run_experiment(ExperimentConfig())
    store.save(result)
    destination = tmp_path / "archive.json"
    destination.write_bytes(b"previous")
    monkeypatch.setattr(archives, "MAX_ARCHIVE_BYTES", 256)
    with pytest.raises(ValueError, match="limit"):
        export_archive(store, destination)
    assert destination.read_bytes() == b"previous"
    with pytest.raises(ValueError, match="overlaps"):
        export_archive(store, tmp_path / "experiments.sqlite3")
    assert store.get(result["experiment_id"]) == result
