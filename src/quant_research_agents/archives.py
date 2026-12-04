"""Portable, checked SQL experiment snapshots; never execute SQL from archives."""

import hashlib
import json
from contextlib import closing
from pathlib import Path
from typing import Literal

from pydantic import Field

from .artifacts import atomic_binary_output
from .evidence import content_digest
from .models import StrictModel
from .store import ExperimentStore

MAX_ARCHIVE_BYTES = 100_000_000


class Archive(StrictModel):
    schema_version: Literal[1]
    experiments: list[dict] = Field(max_length=1000)
    content_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


def export_archive(store: ExperimentStore, path: Path) -> dict:
    if not store.database_url:
        database = (store.workspace / "experiments.sqlite3").resolve()
        if path.resolve() in {
            Path(str(database) + suffix) for suffix in ("", "-wal", "-shm", "-journal")
        }:
            raise ValueError("archive destination overlaps the experiment database")

    digest = hashlib.sha256(b"[")
    count = 0
    with atomic_binary_output(path) as stream, closing(store.iter_snapshot()) as rows:
        stream.write(b'{"schema_version":1,"experiments":[')
        for result in rows:
            encoded = json.dumps(
                result, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
            item = (b"," if count else b"") + encoded
            if stream.tell() + len(item) > MAX_ARCHIVE_BYTES:
                raise ValueError("archive exceeds the 100 MB limit")
            stream.write(item)
            digest.update(item)
            count += 1
        digest.update(b"]")
        stream.write(b'],"content_sha256":"' + digest.hexdigest().encode() + b'"}')
        if stream.tell() > MAX_ARCHIVE_BYTES:
            raise ValueError("archive exceeds the 100 MB limit")
    return {
        "status": "exported",
        "experiments": count,
        "path": str(path.resolve()),
        "content_sha256": digest.hexdigest(),
    }


def import_archive(store: ExperimentStore, path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(MAX_ARCHIVE_BYTES + 1)
    if len(raw) > MAX_ARCHIVE_BYTES:
        raise ValueError("archive exceeds the 100 MB limit")
    payload = Archive.model_validate_json(raw)
    if content_digest(payload.experiments) != payload.content_sha256:
        raise ValueError("archive content fingerprint does not match")
    ids = [result.get("experiment_id") for result in payload.experiments]
    if len(set(ids)) != len(ids):
        raise ValueError("archive contains duplicate experiment IDs")
    store.save_many(payload.experiments)
    return {"status": "imported", "experiments": len(ids), "content_sha256": payload.content_sha256}
