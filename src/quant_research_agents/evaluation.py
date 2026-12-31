"""Live development evaluations with isolated databases and retained failures."""

import hashlib
import json
import random
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from .artifacts import write_json
from .case_scoring import EvaluationCase as EvaluationCase
from .case_scoring import score_case as score_case
from .evidence import content_digest
from .models import RunLimits
from .provenance import capture_provenance
from .providers import describe_model, failure_details, is_local, selected_model
from .retrieval import EvidenceIndex
from .runtime import run_research


def _write_checkpoint(path: Path, payload: dict) -> None:
    write_json(path, payload)


def _resumable(previous: dict, current: dict) -> dict:
    """Continue only when every remaining attempt would run under the same conditions."""
    if previous.get("status") == "completed":
        raise ValueError("this evaluation is already complete")
    changed = [
        key
        for key in (
            "mode",
            "model",
            "cases_sha256",
            "corpus_sha256",
            "schedule",
            "runtime_settings",
        )
        if previous.get(key) != current[key]
    ]
    # Documentation commits may land during a long run. Code and package changes may not.
    changed += [
        key
        for key in ("source_sha256", "packages", "python")
        if previous.get("provenance", {}).get(key) != current["provenance"][key]
    ]
    if changed:
        raise ValueError(f"cannot resume: {', '.join(changed)} changed since the first run")
    previous["status"] = "running"
    previous.setdefault("resumed_at", []).append(current["started_at"])
    return previous


def plan_evaluation(
    cases_path: Path,
    trials: int = 1,
    seed: int = 42,
    limits: RunLimits | None = None,
    case_ids: list[str] | None = None,
    architectures: list[str] | None = None,
    evidence_index: EvidenceIndex | None = None,
) -> dict:
    limits = RunLimits.model_validate(limits or {})
    if type(trials) is not int or not 1 <= trials <= 20:
        raise ValueError("trials must be an integer between 1 and 20")
    if type(seed) is not int:
        raise ValueError("shuffle seed must be an integer")
    if cases_path.stat().st_size > 1_000_000:
        raise ValueError("evaluation cases exceed the 1 MB limit")
    source = cases_path.read_bytes()
    raw = json.loads(source)
    if not isinstance(raw, list) or not 1 <= len(raw) <= 100:
        raise ValueError("evaluation requires between 1 and 100 cases")
    cases = [EvaluationCase.model_validate(case).model_dump() for case in raw]
    known = {case["id"] for case in cases}
    if len(known) != len(cases):
        raise ValueError("evaluation case IDs must be unique")
    if case_ids is not None:
        if not case_ids or len(case_ids) != len(set(case_ids)) or not set(case_ids) <= known:
            raise ValueError("selected case IDs must be nonempty, unique, and known")
        cases = [case for case in cases if case["id"] in case_ids]
    architectures = ["single", "multi"] if architectures is None else architectures
    if (
        not architectures
        or len(architectures) != len(set(architectures))
        or not set(architectures) <= {"single", "multi"}
    ):
        raise ValueError("architectures must be a nonempty unique selection of single and multi")
    schedule = [
        {"case_id": case["id"], "architecture": architecture, "trial": trial}
        for case in cases
        for trial in range(1, trials + 1)
        for architecture in architectures
    ]
    random.Random(seed).shuffle(schedule)
    schedule = [{**entry, "sequence": sequence} for sequence, entry in enumerate(schedule)]
    return {
        "mode": "evaluation-plan",
        "corpus_sha256": (evidence_index or EvidenceIndex()).corpus_sha256,
        "cases_sha256": hashlib.sha256(source).hexdigest(),
        "selected_cases_sha256": content_digest(cases),
        "cases": cases,
        "trials": trials,
        "architectures": architectures,
        "order_seed": seed,
        "runtime_settings": limits.model_dump(),
        "scheduled_runs": len(schedule),
        "schedule": schedule,
        "max_llm_call_allowance": len(schedule) * limits.max_llm_calls,
        "sum_timeout_budgets_seconds": len(schedule) * limits.timeout_seconds,
        "limits": "Preview only: no model calls. Limits are configured per-run allowances, not predicted usage, total wall time, or a dollar budget.",
    }


async def evaluate(
    cases_path: Path,
    workspace: Path,
    trials: int = 1,
    seed: int = 42,
    limits: RunLimits | None = None,
    case_ids: list[str] | None = None,
    architectures: list[str] | None = None,
    evidence_index: EvidenceIndex | None = None,
    resume: Path | None = None,
) -> Path:
    evidence_index = evidence_index or EvidenceIndex()
    plan = plan_evaluation(
        cases_path, trials, seed, limits, case_ids, architectures, evidence_index
    )
    limits = RunLimits.model_validate(plan["runtime_settings"])
    cases = plan["cases"]
    by_id = {case["id"]: case for case in cases}
    schedule = plan["schedule"]
    name = selected_model()
    identity = {"model": describe_model(name), "provenance": capture_provenance(evidence_index)}
    payload = {
        "mode": "live",
        "status": "running",
        "required_model_origin": "provider",
        **identity,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "cases_sha256": plan["cases_sha256"],
        "corpus_sha256": plan["corpus_sha256"],
        "selected_cases_sha256": plan["selected_cases_sha256"],
        "schedule": schedule,
        "cases": cases,
        "trials": trials,
        "runtime_settings": limits.model_dump(),
        "order_seed": seed,
        "scheduled_runs": len(schedule),
        "database_policy": "fresh SQLite database per case, trial and architecture",
        "versions": {name: version(name) for name in ("quant-research-agents", "google-adk")},
        "results": [],
        "limits": "Small development set, not a held-out benchmark. Automated checks do not "
        "measure citation entailment, prose accuracy, or planner reasoning. "
        "Review traces manually before comparing architectures.",
    }
    if resume is None:
        directory = Path(workspace) / "evaluations" / uuid.uuid4().hex
        directory.mkdir(parents=True)
        destination = directory / "evaluation.json"
    else:
        destination = Path(resume)
        directory = destination.parent
        payload = _resumable(json.loads(destination.read_text()), payload)
    recorded = {entry["sequence"] for entry in payload["results"]}
    _write_checkpoint(destination, payload)
    try:
        for planned in schedule:
            if planned["sequence"] in recorded:
                continue
            sequence, architecture, trial = (
                planned["sequence"],
                planned["architecture"],
                planned["trial"],
            )
            case = by_id[planned["case_id"]]
            # Fresh databases prevent either architecture from seeing a previous
            # trial's experiments. DATABASE_URL intentionally does not apply here.
            run_workspace = directory / f"attempt-{sequence:04d}"
            restarts = 0
            while run_workspace.exists():
                # An interrupted attempt keeps its files; its restart starts clean.
                restarts += 1
                run_workspace = directory / f"attempt-{sequence:04d}-restart-{restarts}"
            entry = {
                "case_id": case["id"],
                "architecture": architecture,
                "trial": trial,
                "sequence": sequence,
                "restarts": restarts,
            }
            try:
                outcome = await run_research(
                    case["prompt"],
                    run_workspace,
                    architecture,
                    mode="live",
                    limits=limits,
                    evidence_index=evidence_index,
                )
                score = score_case(case, outcome, evidence_index)
                score["checks"]["provider_run"] = outcome.get("model_origin") == "provider"
                score["automated_pass"] = all(score["checks"].values())
                entry.update(**score, run=outcome)
            except Exception as error:
                artifacts = list((run_workspace / "runs").glob("*/run.json"))
                failure = failure_details(error)
                if failure["category"] == "provider" and is_local(name):
                    # A stopped local server would fail every remaining attempt. Stop
                    # here instead; --resume repeats this attempt.
                    describe_model(name)
                entry.update(
                    automated_pass=False,
                    error_type=type(error).__name__,
                    failure=failure,
                    run=json.loads(artifacts[0].read_text()) if artifacts else None,
                )
            payload["results"].append(entry)
            _write_checkpoint(destination, payload)
        payload["status"] = "completed"
    finally:
        if payload["status"] == "running":
            payload["status"] = "interrupted"
        payload["finished_at"] = datetime.now(timezone.utc).isoformat()
        _write_checkpoint(destination, payload)
    return destination
