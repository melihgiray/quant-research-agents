"""Check experiment identity, aligned accounting streams, and derived metrics."""

import hashlib
import json
import math
from datetime import date

import pandas as pd
from pydantic import Field

from .experiment import compute_metrics
from .models import ExperimentConfig, StrictModel


class Manifest(StrictModel):
    engine_version: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    data_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    synthetic: bool = Field(strict=True)
    config: ExperimentConfig
    evaluation_start: str
    evaluation_end: str
    observations: int = Field(ge=2, strict=True)
    dataset_provenance: dict | None = None


class ReturnRow(StrictModel):
    date: str
    gross: float = Field(strict=True)
    cost: float = Field(ge=0, strict=True)
    net: float = Field(gt=-1, strict=True)
    turnover: float = Field(ge=0, strict=True)


class Metrics(StrictModel):
    annual_return: float = Field(strict=True)
    annual_volatility: float = Field(ge=0, strict=True)
    sharpe: float | None = Field(strict=True)
    max_drawdown: float = Field(ge=-1, le=0, strict=True)


class ExperimentResult(StrictModel):
    experiment_id: str = Field(pattern=r"^[a-f0-9]{20}$")
    manifest: Manifest
    metrics: dict[str, Metrics]
    series: dict[str, list[ReturnRow]]
    limitations: list[str] = Field(min_length=1)


def validate_result(result: dict) -> dict:
    """Return recomputed metrics; raise before trusting inconsistent stored data."""
    parsed = ExperimentResult.model_validate(result)
    manifest = result["manifest"]
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:20]
    if parsed.experiment_id != identity:
        raise ValueError("experiment identity does not match its manifest")
    if parsed.manifest.dataset_provenance is not None:
        from .dataset_registry import DatasetRecord

        record = DatasetRecord.model_validate(parsed.manifest.dataset_provenance)
        if (
            record.dataset_id != manifest["dataset_id"]
            or record.data_sha256 != manifest["data_sha256"]
            or record.metadata.synthetic != manifest["synthetic"]
        ):
            raise ValueError("dataset provenance does not match the experiment manifest")
    variants = {"baseline", "volatility_scaled"}
    if set(parsed.series) != variants or set(parsed.metrics) != variants:
        raise ValueError("experiment must contain exactly both strategy variants")
    reference = None
    computed = {}
    for name, rows in parsed.series.items():
        dates = [row.date for row in rows]
        if any(date.fromisoformat(day).isoformat() != day for day in dates):
            raise ValueError("return dates must use ISO daily format")
        if len(dates) != parsed.manifest.observations or dates != sorted(set(dates)):
            raise ValueError("return dates must be unique, ordered, and match observations")
        if dates[0] != manifest["evaluation_start"] or dates[-1] != manifest["evaluation_end"]:
            raise ValueError("return dates do not match the evaluation window")
        if reference is not None and reference != dates:
            raise ValueError("strategy variants must share exactly the same dates")
        reference = dates
        for row in rows:
            if not math.isclose(row.net, row.gross - row.cost, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("net returns do not reconcile with gross returns and costs")
            if not math.isclose(
                row.cost,
                row.turnover * parsed.manifest.config.cost_bps / 10000,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError("costs do not reconcile with turnover and configuration")
        computed[name] = compute_metrics(pd.Series([row.net for row in rows]))
        for key, value in computed[name].items():
            stored = getattr(parsed.metrics[name], key)
            if stored is None and value is None:
                continue
            if (
                stored is None
                or value is None
                or not math.isclose(stored, value, rel_tol=1e-10, abs_tol=1e-12)
            ):
                raise ValueError("stored metrics do not match return series")
    return computed
