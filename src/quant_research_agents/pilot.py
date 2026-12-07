"""Repeatable offline checkpoint over identical public case definitions."""

import uuid
from pathlib import Path

from .artifacts import write_json
from .case_scoring import score_case
from .catalog import pilot_cases
from .evidence import content_digest
from .retrieval import EvidenceIndex


async def run_pilot(
    workspace: Path, framework, architectures, run, evidence_index: EvidenceIndex | None = None
):
    evidence_index = evidence_index or EvidenceIndex()
    cases = pilot_cases()
    directory = workspace / "pilots" / uuid.uuid4().hex
    target = directory / "pilot.json"
    payload = {
        "schema_version": 2,
        "corpus_sha256": evidence_index.corpus_sha256,
        "mode": "offline-integration",
        "framework": framework,
        "cases_sha256": content_digest(cases),
        "cases": cases,
        "entries": [],
        "status": "running",
    }
    write_json(target, payload)
    try:
        for case in cases:
            for architecture in architectures:
                attempt = directory / architecture / case["id"]
                entry = {"case_id": case["id"], "architecture": architecture, "trial": 1}
                try:
                    result = await run(case, architecture, attempt)
                    entry.update(run=result, **score_case(case, result, evidence_index))
                except Exception as error:
                    entry.update(automated_pass=False, error_type=type(error).__name__)
                payload["entries"].append(entry)
                write_json(target, payload)
        payload["status"] = (
            "passed" if all(e["automated_pass"] for e in payload["entries"]) else "failed"
        )
    finally:
        if payload["status"] == "running":
            payload["status"] = "interrupted"
        write_json(target, payload)
    return {
        "status": payload["status"],
        "attempts": len(payload["entries"]),
        "pilot": str(target.resolve()),
    }


async def adk_pilot(workspace, evidence_index: EvidenceIndex | None = None):
    evidence_index = evidence_index or EvidenceIndex()
    from .demo_model import ScriptedDemoModel
    from .models import ExperimentConfig
    from .runtime import run_research

    async def run(case, architecture, attempt):
        def model(role):
            return ScriptedDemoModel(
                role=role,
                config=ExperimentConfig(**case.get("expected_config", {})),
                refuse=case["expected_status"] == "refused",
            )

        return await run_research(
            case["prompt"],
            attempt,
            architecture,
            model_factory=model,
            evidence_index=evidence_index,
        )

    return await run_pilot(workspace, "adk", ("single", "multi"), run, evidence_index)
