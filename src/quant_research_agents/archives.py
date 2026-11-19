"""Portable, checked SQL experiment snapshots; never execute SQL from archives."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from .artifacts import write_json
from .evidence import content_digest
from .models import StrictModel
from .store import ExperimentStore


class Archive(StrictModel):
    schema_version: Literal[1]
    experiments: list[dict] = Field(max_length=1000)
    content_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def export_archive(store: ExperimentStore, path: Path) -> dict:
    results = store.snapshot()
    payload = {
        "schema_version": 1,
        "experiments": results,
        "content_sha256": content_digest(results),
    }
    write_json(path, payload)
    return {
        "status": "exported",
        "experiments": len(results),
        "path": str(path.resolve()),
        "content_sha256": payload["content_sha256"],
    }


def import_archive(store: ExperimentStore, path: Path) -> dict:
    if path.stat().st_size > 100_000_000:
        raise ValueError("archive exceeds the 100 MB limit")
    payload = Archive.model_validate_json(path.read_bytes())
    if content_digest(payload.experiments) != payload.content_sha256:
        raise ValueError("archive content fingerprint does not match")
    ids = [result.get("experiment_id") for result in payload.experiments]
    if len(set(ids)) != len(ids):
        raise ValueError("archive contains duplicate experiment IDs")
    store.save_many(payload.experiments)
    return {"status": "imported", "experiments": len(ids), "content_sha256": payload.content_sha256}
