"""Bounded parameter sensitivity studies, with no automatic winner selection."""

from pathlib import Path

from .artifacts import write_json
from .dataset_registry import DatasetRegistry
from .evidence import content_digest
from .local_research import run_registered
from .models import ExperimentConfig
from .store import ExperimentStore


def run_sweep(
    workspace: Path, dataset_id: str, configurations: list[dict], database_url: str | None = None
) -> dict:
    if not isinstance(configurations, list) or not 1 <= len(configurations) <= 20:
        raise ValueError("sweep requires 1 to 20 explicit configurations")
    configs = [ExperimentConfig.model_validate(config) for config in configurations]
    if len({content_digest(config.model_dump()) for config in configs}) != len(configs):
        raise ValueError("sweep configurations must be distinct")
    registry = DatasetRegistry(workspace)
    results = [run_registered(registry, dataset_id, config) for config in configs]
    # Validate and compute the complete study before committing any records.
    ExperimentStore(workspace, database_url).save_many(results)
    windows = {
        (
            r["manifest"]["evaluation_start"],
            r["manifest"]["evaluation_end"],
            r["manifest"]["observations"],
        )
        for r in results
    }
    payload = {
        "mode": "offline-sensitivity",
        "dataset_id": dataset_id,
        "common_scoring_window": len(windows) == 1,
        "experiments": [
            {key: result[key] for key in ("experiment_id", "manifest", "metrics")}
            for result in results
        ],
        "limits": "Descriptive parameter sensitivity only. No held-out selection, statistical significance, or automatic best configuration. Different lookbacks can produce incomparable scoring windows.",
    }
    payload["sweep_id"] = content_digest(payload)[:20]
    path = workspace / "sweeps" / (payload["sweep_id"] + ".json")
    write_json(path, payload)
    return {**payload, "json": str(path.resolve())}
