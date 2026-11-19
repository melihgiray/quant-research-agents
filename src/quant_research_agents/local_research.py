"""Explicit offline experiments on registered data; separate from the agent fixture."""

import hashlib
import json
from pathlib import Path

from .artifacts import write_json
from .dataset_registry import DatasetRegistry
from .experiment import run_experiment
from .integrity import validate_result
from .models import ExperimentConfig
from .store import ExperimentStore


def run_registered(registry: DatasetRegistry, dataset_id: str, config: ExperimentConfig) -> dict:
    record, prices = registry.load(dataset_id)
    result = run_experiment(config, prices)
    result["manifest"].update(
        dataset_id=dataset_id, synthetic=record["metadata"]["synthetic"], dataset_provenance=record
    )
    result["experiment_id"] = hashlib.sha256(
        json.dumps(result["manifest"], sort_keys=True).encode()
    ).hexdigest()[:20]
    result["limitations"][0] = (
        "Imported local data; provenance and synthetic status are user declarations, not independently verified."
    )
    result["limitations"][-1] = (
        "Sharpe uses zero risk-free rate. The volatility proxy equally weights the supplied universe."
    )
    validate_result(result)
    return result


def save_registered(
    workspace: Path, dataset_id: str, config: ExperimentConfig, database_url: str | None = None
) -> dict:
    result = run_registered(DatasetRegistry(workspace), dataset_id, config)
    ExperimentStore(workspace, database_url).save(result)
    path = workspace / "experiments" / (result["experiment_id"] + ".json")
    write_json(path, result)
    return {
        "status": "completed",
        "mode": "offline-python",
        "experiment_id": result["experiment_id"],
        "manifest": result["manifest"],
        "metrics": result["metrics"],
        "json": str(path.resolve()),
        "limitations": result["limitations"],
    }
