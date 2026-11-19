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


def test_history_pages_cover_tied_timestamps_without_duplicates(tmp_path):
    store = ExperimentStore(tmp_path)
    ids = []
    for cost in (0, 5, 10, 20, 30):
        result = run_experiment(ExperimentConfig(cost_bps=cost))
        store.save(result)
        ids.append(result["experiment_id"])
    with store.connect() as conn:
        conn.execute("UPDATE experiments SET created_at = ?", ("2026-01-01T00:00:00+00:00",))
    cursor, seen = None, []
    while True:
        page = store.page(2, cursor)
        seen.extend(row["experiment_id"] for row in page["experiments"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == sorted(ids, reverse=True)
    with pytest.raises(ValueError, match="not found"):
        store.page(before="0" * 20)


@pytest.mark.parametrize("limit", [True, 1.5, 0, 21])
def test_history_requires_bounded_integer_limit(tmp_path, limit):
    with pytest.raises(ValueError, match="integer"):
        ExperimentStore(tmp_path).page(limit)
