import json

import pytest

from quant_research_agents.data import demo_prices
from quant_research_agents.dataset_registry import DatasetRegistry

METADATA = {
    "name": "test-panel",
    "source": "generated fixture",
    "license": "MIT",
    "adjustment": "unknown",
    "synthetic": True,
}


def test_registration_is_immutable_idempotent_and_preserves_source(tmp_path):
    source = tmp_path / "prices.csv"
    demo_prices().to_csv(source, index_label="date")
    original = source.read_bytes()
    registry = DatasetRegistry(tmp_path / "workspace")
    record = registry.register(source, METADATA)
    assert registry.register(source, METADATA) == record
    assert source.read_bytes() == original
    assert registry.list() == [record]
    source.write_text("source can change without changing registered data")
    assert registry.load(record["dataset_id"])[1].shape == (1000, 6)
    second = registry.root / record["dataset_id"] / "prices.csv"
    second.write_text(second.read_text().replace("100", "101", 1))
    with pytest.raises(ValueError, match="bytes have changed"):
        registry.load(record["dataset_id"])


def test_metadata_tampering_and_path_traversal_are_rejected(tmp_path):
    source = tmp_path / "prices.csv"
    demo_prices().to_csv(source, index_label="date")
    registry = DatasetRegistry(tmp_path)
    record = registry.register(source, METADATA)
    path = registry.root / record["dataset_id"] / "dataset.json"
    record["metadata"]["synthetic"] = False
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fingerprint"):
        registry.load(record["dataset_id"])
    with pytest.raises(ValueError, match="dataset ID"):
        registry.load("../../secrets")
