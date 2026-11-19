"""Immutable local datasets addressed by data, source bytes, and declared provenance."""

import hashlib
import re
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from .artifacts import write_json
from .data import data_digest
from .datasets import DatasetMetadata, load_price_csv
from .evidence import content_digest
from .models import StrictModel


class DatasetRecord(StrictModel):
    schema_version: Literal[1]
    dataset_id: str = Field(pattern=r"^ds-[a-f0-9]{20}$")
    metadata: DatasetMetadata
    data_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class DatasetRegistry:
    def __init__(self, workspace: Path):
        self.root = Path(workspace) / "datasets"

    def register(self, source: Path, metadata: dict) -> dict:
        metadata = DatasetMetadata.model_validate(metadata).model_dump()
        # Snapshot first, then validate those exact bytes to avoid source-file races.
        if source.stat().st_size > 10_000_000:
            raise ValueError("price CSV exceeds the 10 MB limit")
        raw = source.read_bytes()
        if len(raw) > 10_000_000:
            raise ValueError("price CSV exceeds the 10 MB limit")
        self.root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".import-") as temporary:
            staging = Path(temporary) / "dataset"
            staging.mkdir()
            (staging / "prices.csv").write_bytes(raw)
            prices = load_price_csv(staging / "prices.csv")
            identity = {
                "schema_version": 1,
                "metadata": metadata,
                "data_sha256": data_digest(prices),
                "source_sha256": hashlib.sha256(raw).hexdigest(),
            }
            record = {**identity, "dataset_id": "ds-" + content_digest(identity)[:20]}
            destination = self.root / record["dataset_id"]
            write_json(staging / "dataset.json", record)
            if not destination.exists():
                try:
                    staging.rename(destination)
                except FileExistsError:
                    pass
            saved, _ = self.load(record["dataset_id"])
            if saved != record:
                raise ValueError("dataset identity collision")
            return saved

    def load(self, dataset_id: str):
        if not re.fullmatch(r"ds-[a-f0-9]{20}", dataset_id):
            raise ValueError("dataset ID must use ds- followed by 20 lowercase hex characters")
        directory = self.root / dataset_id
        record = DatasetRecord.model_validate_json(
            (directory / "dataset.json").read_bytes()
        ).model_dump()
        identity = {key: value for key, value in record.items() if key != "dataset_id"}
        if (
            record["dataset_id"] != dataset_id
            or "ds-" + content_digest(identity)[:20] != dataset_id
        ):
            raise ValueError("dataset metadata fingerprint does not match its identity")
        path = directory / "prices.csv"
        if path.stat().st_size > 10_000_000:
            raise ValueError("registered price CSV exceeds the size limit")
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["source_sha256"]:
            raise ValueError("registered source bytes have changed")
        prices = load_price_csv(path)
        if data_digest(prices) != record["data_sha256"]:
            raise ValueError("registered price fingerprint does not match")
        return record, prices

    def list(self) -> list[dict]:
        return [self.load(path.name)[0] for path in sorted(self.root.glob("ds-*")) if path.is_dir()]
