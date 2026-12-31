"""Offline report checking against the current corpus and a fresh synthetic replay."""

import json
import math
from numbers import Real
from pathlib import Path
from typing import Literal

from pydantic import Field

from .evidence import EvidenceDocument, content_digest
from .experiment import run_experiment
from .models import ExperimentConfig, Review, StrictModel
from .reporting import validate_review
from .retrieval import EvidenceIndex


class ReportPayload(StrictModel):
    mode: Literal["scripted", "injected", "live"]
    review: Review
    experiment: dict
    evidence: list[dict]
    macro_context: dict | None = None
    validation: str
    corpus_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


def _same(actual, expected) -> bool:
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(expected, Real) and not isinstance(expected, bool):
        return (
            isinstance(actual, Real)
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12)
        )
    return type(actual) is type(expected) and actual == expected


def verify_payload(payload: dict, index: EvidenceIndex | None = None) -> dict:
    report = ReportPayload.model_validate(payload)
    index = index or EvidenceIndex()
    expected = report.corpus_sha256 or EvidenceIndex().corpus_sha256
    if expected != index.corpus_sha256:
        raise ValueError("report corpus fingerprint differs from the selected corpus")
    known = {d["id"]: d for d in index.documents}
    seen = set()
    for item in report.evidence:
        document = EvidenceDocument.model_validate(
            {k: item[k] for k in EvidenceDocument.model_fields}
        ).model_dump()
        identifier = document["id"]
        if identifier in seen or identifier not in known:
            raise ValueError("evidence IDs must be unique and present in the current corpus")
        seen.add(identifier)
        digest = content_digest(document)
        if digest != item.get("content_sha256") or digest != known[identifier]["content_sha256"]:
            raise ValueError("evidence content fingerprint does not match the current corpus")
    validate_review(report.review, report.experiment, report.evidence, report.macro_context)
    manifest = report.experiment["manifest"]
    if manifest.get("synthetic") is not True:
        raise ValueError("offline replay supports only the bundled synthetic fixture")
    replay = run_experiment(ExperimentConfig.model_validate(manifest["config"]))
    if not _same(report.experiment, replay):
        raise ValueError("report experiment does not match a fresh synthetic replay")
    return {
        "status": "verified",
        "mode": report.mode,
        "corpus_sha256": index.corpus_sha256,
        "experiment_id": replay["experiment_id"],
        "checks": [
            "structured numerical claims",
            "numbers and real-data claims in prose",
            "current corpus content",
            "synthetic replay within numerical tolerance",
        ],
        "limits": "Does not authenticate the author, prove retrieval occurred, validate external macro context, or check qualitative statements, spelled-out numbers, citation entailment, and the Markdown or HTML copies.",
    }


def verify_report(path: Path, index: EvidenceIndex | None = None) -> dict:
    if path.stat().st_size > 10_000_000:
        raise ValueError("report exceeds the 10 MB offline verification limit")
    try:
        return verify_payload(json.loads(path.read_text()), index)
    except (KeyError, TypeError) as error:
        raise ValueError("report is missing required structured fields") from error


def replay_experiment(result: dict, workspace: Path) -> dict:
    """Recompute a stored experiment using its explicit local dataset identity."""
    from .data import DATASET_ID
    from .dataset_registry import DatasetRegistry
    from .integrity import validate_result
    from .local_research import run_registered

    validate_result(result)
    manifest = result["manifest"]
    config = ExperimentConfig.model_validate(manifest["config"])
    if manifest.get("dataset_provenance") is not None:
        replay = run_registered(DatasetRegistry(workspace), manifest["dataset_id"], config)
    elif manifest["dataset_id"] == DATASET_ID and manifest["synthetic"] is True:
        replay = run_experiment(config)
    else:
        raise ValueError("replay requires the bundled fixture or a registered local dataset")
    if not _same(result, replay):
        raise ValueError("stored experiment does not match a fresh replay")
    return {
        "status": "verified",
        "experiment_id": result["experiment_id"],
        "dataset_id": manifest["dataset_id"],
        "data_sha256": manifest["data_sha256"],
        "checks": [
            "experiment integrity",
            "source data fingerprint",
            "fresh Python replay within numerical tolerance",
        ],
        "limits": "Reproducibility does not establish data authenticity, source licensing, or economic validity.",
    }
