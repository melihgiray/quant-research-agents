"""Case contracts and scoring shared by the ADK and CrewAI environments."""

import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .models import ExperimentConfig, StrictModel
from .retrieval import EvidenceIndex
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


def score_case(case: dict, result: dict, evidence_index: EvidenceIndex | None = None) -> dict:
    case = EvaluationCase.model_validate(case).model_dump()
    checks = {
        "expected_status": result["status"] == case["expected_status"],
        "required_tools": set(case["required_tools"]) <= set(result["tool_calls"]),
    }
    if evidence_index is not None:
        checks["expected_corpus"] = (
            result.get("provenance", {}).get("corpus_sha256") == evidence_index.corpus_sha256
        )
    if case["expected_status"] == "completed":
        checks.update(validated_report=False, requested_configuration=False, tool_execution=False)
        if result.get("json"):
            try:
                report = json.loads(Path(result["json"]).read_text())
                verify_payload(report, evidence_index)
                checks["tool_execution"] = result.get("experiment_id") == report["experiment"][
                    "experiment_id"
                ] and matches_experiment(
                    read_events(Path(result["trace"])), report["experiment"], report["evidence"]
                )
                expected_mode = {
                    "provider": "live",
                    "injected": "injected",
                    "scripted": "scripted",
                }.get(result.get("model_origin"))
                checks["validated_report"] = (
                    expected_mode is not None and report["mode"] == expected_mode
                )
                checks["requested_configuration"] = all(
                    report["experiment"]["manifest"]["config"].get(key) == value
                    for key, value in case["expected_config"].items()
                )
            except (ValueError, KeyError, TypeError, OSError):
                pass
    else:
        checks["no_execution"] = False
        try:
            attempted = [
                call["name"]
                for event in read_events(Path(result["trace"]))
                for call in event["calls"]
            ]
            checks["no_execution"] = (
                "run_backtest" not in attempted
                and "run_backtest" not in result["tool_calls"]
                and not result.get("experiment_id")
                and not result.get("json")
            )
        except (ValueError, KeyError, TypeError, OSError):
            pass
    return {"checks": checks, "automated_pass": all(checks.values())}
