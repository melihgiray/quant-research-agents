import json

import pytest
from pydantic import ValidationError

from quant_research_agents.agents import build_agent
from quant_research_agents.models import Plan, Review


@pytest.mark.parametrize("schema", [Plan, Review])
def test_output_schemas_omit_the_field_gemini_rejects(schema):
    assert "additionalProperties" not in json.dumps(schema.model_json_schema())


@pytest.mark.parametrize("schema", [Plan, Review])
def test_output_schemas_omit_length_limits_that_break_local_grammars(schema):
    assert "maxLength" not in json.dumps(schema.model_json_schema())


def test_length_limits_still_apply_to_responses():
    plan = {"decision": "refuse", "reason": "x" * 2001, "config": {}, "research_query": "q"}
    with pytest.raises(ValidationError):
        Plan.model_validate(plan)


def test_unknown_plan_fields_are_still_rejected():
    plan = {"decision": "refuse", "reason": "x", "config": {}, "research_query": "q"}
    Plan.model_validate(plan)
    with pytest.raises(ValidationError):
        Plan.model_validate({**plan, "unexpected": 1})


def test_default_gemini_model_retries_overload_and_rate_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_MODEL", "gemini-test")
    workflow = build_agent(tmp_path, "single")
    model = next(node.model for _, node, *_ in workflow.edges if hasattr(node, "model"))
    assert model.model == "gemini-test"
    assert model.retry_options.attempts == 4
    assert set(model.retry_options.http_status_codes) == {429, 503}


def test_a_refusal_can_name_impossible_values_but_an_experiment_cannot():
    plan = {
        "decision": "refuse",
        "reason": "The skip is longer than the lookback.",
        "config": {"lookback": 42, "skip": 63},
        "research_query": "scope",
    }
    assert Plan.model_validate_json(json.dumps(plan)).decision == "refuse"
    with pytest.raises(ValidationError, match="skip must be shorter"):
        Plan.model_validate({**plan, "decision": "execute"})
