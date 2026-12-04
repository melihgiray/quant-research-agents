"""Live development evaluations with isolated databases and retained failures."""

import hashlib
import json
import random
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .artifacts import write_json
from .evidence import content_digest
from .models import ExperimentConfig, RunLimits, StrictModel
from .runtime import run_research
from .trajectory import matches_experiment, read_events
from .verification import verify_payload


class EvaluationCase(StrictModel):
    id: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=8000)
    expected_status: Literal["completed", "refused"]
    required_tools: list[
        Literal["search_methodology", "list_experiments", "run_backtest", "fetch_macro_context"]
    ] = Field(default_factory=list)
    expected_config: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_expectations(self):
        if len(self.required_tools) != len(set(self.required_tools)):
            raise ValueError("required tools must be unique")
        if self.expected_status == "refused" and self.expected_config:
            raise ValueError("refusal cases cannot require experiment parameters")
        if not self.expected_config.keys() <= ExperimentConfig.model_fields.keys():
            raise ValueError("expected configuration contains unknown parameters")
        for key, value in self.expected_config.items():
            allowed = (int, float) if key == "cost_bps" else (int,)
            if type(value) not in allowed:
                raise ValueError("expected parameters must use numeric JSON values")
        ExperimentConfig.model_validate(self.expected_config)
        return self


def score_case(case: dict, result: dict) -> dict:
    case = EvaluationCase.model_validate(case).model_dump()
    checks = {
        "expected_status": result["status"] == case["expected_status"],
        "required_tools": set(case["required_tools"]) <= set(result["tool_calls"]),
    }
    if case["expected_status"] == "completed":
        checks.update(validated_report=False, requested_configuration=False, tool_execution=False)
        if result.get("json"):
            try:
                report = json.loads(Path(result["json"]).read_text())
                verify_payload(report)
                checks["tool_execution"] = result.get("experiment_id") == report["experiment"][
                    "experiment_id"
                ] and matches_experiment(read_events(Path(result["trace"])), report["experiment"])
                checks["validated_report"] = report["mode"] == (
                    "injected" if result.get("model_origin") == "injected" else "live"
                )
                checks["requested_configuration"] = all(
                    report["experiment"]["manifest"]["config"].get(key) == value
                    for key, value in case["expected_config"].items()
                )
            except (ValueError, KeyError, TypeError, OSError):
                pass
    else:
        checks["no_execution"] = "run_backtest" not in result["tool_calls"]
    return {"checks": checks, "automated_pass": all(checks.values())}


def _write_checkpoint(path: Path, payload: dict) -> None:
    write_json(path, payload)


def plan_evaluation(
    cases_path: Path,
    trials: int = 1,
    seed: int = 42,
    limits: RunLimits | None = None,
    case_ids: list[str] | None = None,
    architectures: list[str] | None = None,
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
) -> Path:
    plan = plan_evaluation(cases_path, trials, seed, limits, case_ids, architectures)
    limits = RunLimits.model_validate(plan["runtime_settings"])
    cases = plan["cases"]
    by_id = {case["id"]: case for case in cases}
    schedule = plan["schedule"]
    directory = Path(workspace) / "evaluations" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    destination = directory / "evaluation.json"
    payload = {
        "mode": "live",
        "status": "running",
        "required_model_origin": "provider",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "cases_sha256": plan["cases_sha256"],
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
    _write_checkpoint(destination, payload)
    try:
        for planned in schedule:
            sequence, architecture, trial = (
                planned["sequence"],
                planned["architecture"],
                planned["trial"],
            )
            case = by_id[planned["case_id"]]
            # Fresh databases prevent either architecture from seeing a previous
            # trial's experiments. DATABASE_URL intentionally does not apply here.
            run_workspace = directory / f"attempt-{sequence:04d}"
            entry = {
                "case_id": case["id"],
                "architecture": architecture,
                "trial": trial,
                "sequence": sequence,
            }
            try:
                outcome = await run_research(
                    case["prompt"], run_workspace, architecture, mode="live", limits=limits
                )
                score = score_case(case, outcome)
                score["checks"]["provider_run"] = outcome.get("model_origin") == "provider"
                score["automated_pass"] = all(score["checks"].values())
                entry.update(**score, run=outcome)
            except Exception as error:
                artifacts = list((run_workspace / "runs").glob("*/run.json"))
                entry.update(
                    automated_pass=False,
                    error_type=type(error).__name__,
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
