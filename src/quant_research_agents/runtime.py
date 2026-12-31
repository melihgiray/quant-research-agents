import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .agents import build_agent
from .demo_model import ScriptedDemoModel
from .models import RunLimits
from .provenance import capture_provenance
from .providers import failure_details, is_local, require_model_access, selected_model
from .retrieval import EvidenceIndex

DEFAULT_REQUEST = (
    "Compare baseline momentum with volatility-scaled momentum using the bundled synthetic "
    "dataset, default parameters and 5 basis points of costs. Cite methodology and save a report."
)


async def run_research(
    request: str,
    workspace: Path,
    architecture="multi",
    mode="live",
    model_factory=None,
    database_url: str | None = None,
    limits: RunLimits | None = None,
    evidence_index: EvidenceIndex | None = None,
) -> dict:
    """Execute one session. Omit database_url for SQLite in the given workspace."""
    evidence_index = evidence_index or EvidenceIndex()
    limits = RunLimits.model_validate(limits or {})
    if mode not in {"live", "scripted"}:
        raise ValueError("mode must be live or scripted")
    if mode == "scripted" and request != DEFAULT_REQUEST:
        raise ValueError("scripted mode only supports the fixed demonstration request")
    if mode == "live" and model_factory is None:
        require_model_access(selected_model())
    run_id = uuid.uuid4().hex
    directory = Path(workspace) / "runs" / run_id
    directory.mkdir(parents=True)
    started = time.perf_counter()
    model_name = "scripted-integration-fixture" if mode == "scripted" else selected_model()
    origin = (
        "injected"
        if model_factory is not None
        else "scripted"
        if mode == "scripted"
        else "provider"
    )
    metadata = {
        "model_origin": origin,
        "schema_version": 1,
        "runtime_settings": limits.model_dump(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "provenance": capture_provenance(evidence_index),
        "run_id": run_id,
        "mode": origin if origin == "injected" else mode,
        "framework": "adk",
        "architecture": architecture,
        "model": None if origin == "injected" else model_name,
        "request": request,
        "trace": str((directory / "trace.jsonl").resolve()),
        "status": "running",
        "prompt_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
        "usage_observed": False,
        # Local runs have no API charge; electricity and hardware are not counted.
        "estimated_cost_usd": 0.0 if origin == "provider" and is_local(model_name) else None,
        "tool_calls": [],
        "review_repair_attempts": 0,
        "plan_mismatches": 0,
        "model_calls": 0,
        "error_type": None,
        "failure": None,
    }
    sessions = InMemorySessionService()
    factory = (
        model_factory or (lambda role: ScriptedDemoModel(role=role))
        if mode == "scripted"
        else model_factory
    )
    runner = None

    def count_model_call(callback_context, llm_request):
        # ADK runs this callback just before its own limit check, so the call that
        # trips the limit reaches this point but is never sent to a model.
        metadata["model_calls"] = min(metadata["model_calls"] + 1, limits.max_llm_calls)

    try:
        agent = build_agent(
            Path(workspace),
            architecture,
            database_url=database_url,
            model_factory=factory,
            review_repair=limits.review_repair,
            plan_guard=limits.plan_guard,
            before_model_callback=count_model_call,
            evidence_index=evidence_index,
        )
        runner = Runner(app_name="quant_research_agents", node=agent, session_service=sessions)
        await sessions.create_session(
            app_name="quant_research_agents",
            user_id="local",
            session_id=run_id,
            state={"run_id": run_id, "mode": "injected" if origin == "injected" else mode},
        )
        async with asyncio.timeout(limits.timeout_seconds):
            with (directory / "trace.jsonl").open("w") as trace:
                async for event in runner.run_async(
                    user_id="local",
                    session_id=run_id,
                    new_message=types.Content(role="user", parts=[types.Part(text=request)]),
                    run_config=RunConfig(max_llm_calls=limits.max_llm_calls),
                ):
                    calls = [
                        {"id": call.id, "name": call.name, "args": call.args}
                        for call in event.get_function_calls()
                    ]
                    metadata["tool_calls"].extend(call["name"] for call in calls)
                    for key in ("review_repair_attempts", "plan_mismatches"):
                        if key in event.actions.state_delta:
                            metadata[key] = event.actions.state_delta[key]
                    usage = getattr(event, "usage_metadata", None)
                    if usage:
                        metadata["usage_observed"] = True
                        metadata["prompt_tokens"] += usage.prompt_token_count or 0
                        metadata["output_tokens"] += usage.candidates_token_count or 0
                        metadata["thinking_tokens"] += usage.thoughts_token_count or 0
                        metadata["total_tokens"] += usage.total_token_count or 0
                    record = {
                        "event_id": event.id,
                        "timestamp": event.timestamp,
                        "author": event.author,
                        "text": "\n".join(
                            part.text
                            for part in (event.content.parts if event.content else [])
                            if part.text and not part.thought
                        )[:12000],
                        "calls": calls,
                        "responses": [
                            response.model_dump(mode="json")
                            for response in event.get_function_responses()
                        ],
                    }
                    trace.write(json.dumps(record, allow_nan=False) + "\n")
                    trace.flush()
        session = await sessions.get_session(
            app_name="quant_research_agents", user_id="local", session_id=run_id
        )
        outcome = session.state.get("outcome")
        if not outcome:
            raise RuntimeError("workflow ended without a validated report or explicit refusal")
        metadata.update(outcome)
        return metadata
    except asyncio.CancelledError:
        metadata.update(status="interrupted", error_type="CancelledError")
        raise
    except Exception as error:
        metadata.update(
            status="failed",
            error_type=type(error).__name__,
            failure=failure_details(error),
        )
        raise
    finally:
        metadata["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        if not metadata["usage_observed"]:
            for key in ("prompt_tokens", "output_tokens", "thinking_tokens", "total_tokens"):
                metadata[key] = None
        (directory / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False))
        if runner is not None:
            await runner.close()
