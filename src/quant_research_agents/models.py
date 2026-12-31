from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        # The Gemini Developer API rejects additionalProperties in response_schema.
        # Unknown fields are still rejected when the response is validated.
        schema = handler(core_schema)
        body = handler.resolve_ref_schema(schema)
        body.pop("additionalProperties", None)
        # Ollama compiles maxLength into a grammar repetition and can reject the whole
        # request when it is large. Length limits still apply to the parsed response.
        for field in body.get("properties", {}).values():
            field.pop("maxLength", None)
        return schema


class RunLimits(StrictModel):
    max_llm_calls: int = Field(default=16, ge=1, le=64, strict=True)
    timeout_seconds: float = Field(default=180, ge=1, le=3600)
    review_repair: bool = Field(default=True, strict=True)
    plan_guard: bool = Field(default=True, strict=True)


class ExperimentConfig(StrictModel):
    lookback: int = Field(default=252, ge=42, le=504)
    skip: int = Field(default=21, ge=1, le=63)
    rebalance: int = Field(default=21, ge=1, le=63)
    cost_bps: float = Field(default=5.0, ge=0, le=100)

    @model_validator(mode="after")
    def ordered_windows(self):
        if self.skip >= self.lookback:
            raise ValueError("skip must be shorter than lookback")
        return self


class Plan(StrictModel):
    decision: Literal["execute", "refuse"]
    reason: str = Field(min_length=1, max_length=2000)
    config: ExperimentConfig
    research_query: str = Field(min_length=1, max_length=500)

    @model_validator(mode="before")
    @classmethod
    def replace_invalid_refused_config(cls, data):
        """A refusal runs nothing, so impossible requested values must not block it."""
        if isinstance(data, dict) and data.get("decision") == "refuse":
            try:
                ExperimentConfig.model_validate(data.get("config"))
            except ValidationError:
                return {**data, "config": {}}
        return data


class Claim(StrictModel):
    variant: Literal["baseline", "volatility_scaled"]
    metric: Literal["annual_return", "annual_volatility", "sharpe", "max_drawdown"]
    value: float


class Review(StrictModel):
    status: Literal["completed", "refused"]
    summary: str = Field(min_length=1, max_length=4000)
    citations: list[str] = Field(max_length=10)
    claims: list[Claim] = Field(max_length=16)
    # Required for completed experiments by validate_review, where a gap can be corrected.
    # A refusal has no experiment to qualify, and the coordinator's refusal needs none.
    limitations: list[str] = Field(max_length=12)
