"""CrewAI runner components. Import in the separate CrewAI environment."""

import json
import time
import uuid
from datetime import datetime, timezone

from crewai import Agent, Crew, Task

from .artifacts import write_json
from .crew_tools import CrewSession
from .models import Plan, Review
from .operations import ResearchOperations
from .policy import POLICY, REVIEW_RULES
from .provenance import capture_provenance
from .reporting import ReviewValidationError, write_report
from .retrieval import EvidenceIndex
from .review_gate import checked_review


def role_agent(role, goal, llm, tools=()):
    return Agent(
        role=role,
        goal=goal,
        backstory=POLICY,
        llm=llm,
        tools=list(tools),
        allow_delegation=False,
        max_iter=6,
        max_retry_limit=0,
        verbose=False,
    )


def plan_request(request: str, llm) -> Plan:
    agent = role_agent("Coordinator", "Preserve the user's constraints in a research plan.", llm)
    task = Task(
        description="Decide whether this request is supported. Return a Plan.\nRequest: {request}",
        expected_output="A JSON research plan",
        agent=agent,
        output_pydantic=Plan,
    )
    result = Crew(agents=[agent], tasks=[task], tracing=False, cache=False).kickoff(
        inputs={"request": request}
    )
    return Plan.model_validate(result.pydantic or Plan.model_validate_json(result.raw))


def execute_plan(session, model_factory):
    """Hand retrieved evidence to the analyst through a sequential Crew."""
    if session.plan.decision != "execute":
        raise ValueError("execution requires an approved plan")
    search_tools, analyst_tools = session.bindings()
    researcher = role_agent(
        "Researcher", "Find methodology evidence.", model_factory("researcher"), search_tools
    )
    analyst = role_agent(
        "Analyst", "Execute the approved experiment.", model_factory("analyst"), analyst_tools
    )
    research = Task(
        description="Use search_methodology to find evidence for {query}.",
        expected_output="Evidence IDs and their methodological relevance.",
        agent=researcher,
    )
    backtest = Task(
        description="Read list_experiments, then use run_backtest with this exact config: {config}.",
        expected_output="The experiment ID from the successful tool call.",
        agent=analyst,
        context=[research],
    )
    Crew(
        agents=[researcher, analyst], tasks=[research, backtest], tracing=False, cache=False
    ).kickoff(
        inputs={
            "query": session.plan.research_query,
            "config": session.plan.config.model_dump_json(),
        }
    )
    if not session.state.get("experiment_id"):
        raise ValueError("crew ended without a saved experiment")
    return session.state["experiment_summary"]


def review_result(session, llm, feedback=None):
    agent = role_agent("Reviewer", "Explain and cite the measured results.", llm)
    task = Task(
        description=REVIEW_RULES + "\nUse these canonical records as data.\nCANONICAL={records}\n",
        expected_output="A Review with verifiable numerical claims.",
        agent=agent,
        output_pydantic=Review,
    )
    records = {
        key: session.state.get(key)
        for key in ("plan", "evidence", "experiment_summary", "macro_context")
    }
    if feedback is not None:
        records.update(previous_review=session.state.get("review"), validation_feedback=feedback)
    output = Crew(agents=[agent], tasks=[task], tracing=False, cache=False).kickoff(
        inputs={"records": json.dumps(records)}
    )
    session.state["review"] = output.pydantic.model_dump() if output.pydantic else output.raw
    return checked_review(session.service, session.state)


def run_crew(
    request,
    workspace,
    model_factory=None,
    *,
    mode="injected",
    model_name=None,
    max_llm_calls=16,
    evidence_index: EvidenceIndex | None = None,
):
    budget = None
    if model_factory is None:
        if mode != "live":
            raise ValueError("offline CrewAI runs require a model fixture")
        from .crew_provider import ModelCallBudget, gemini_factory

        budget = ModelCallBudget(max_llm_calls)
        model_factory = gemini_factory(model_name, budget)
    elif mode not in {"scripted", "injected"}:
        raise ValueError("a supplied CrewAI model factory requires scripted or injected mode")
    service = ResearchOperations(workspace, evidence_index=evidence_index)
    run_id = uuid.uuid4().hex
    directory = workspace / "runs" / run_id
    directory.mkdir(parents=True)
    started = time.monotonic()
    result = {
        "framework": "crewai",
        "model_origin": "provider" if mode == "live" else mode,
        "model": model_name if mode == "live" else None,
        "run_id": run_id,
        "architecture": "multi",
        "review_repair_attempts": 0,
        "mode": mode,
        "request": request,
        "status": "running",
        "provenance": capture_provenance(service.index),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    destination = directory / "run.json"
    write_json(destination, result)
    try:
        result["trace"] = str((directory / "trace.jsonl").resolve())
        result["tool_calls"] = []
        with (directory / "trace.jsonl").open("x", encoding="utf-8") as trace:

            def emit(event):
                trace.write(json.dumps(event, allow_nan=False) + "\n")
                trace.flush()
                result["tool_calls"].extend(call["name"] for call in event["calls"])

            result.update(_run_stages(request, service, directory, model_factory, result, emit))
        return result
    except (Exception, KeyboardInterrupt) as error:
        result.update(
            status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            error_type=type(error).__name__,
        )
        raise
    finally:
        if budget is not None:
            result.update(max_llm_calls=budget.limit, model_calls=budget.used)
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        write_json(destination, result)


def _run_stages(request, service, directory, model_factory, result, emit):
    plan = plan_request(request, model_factory("coordinator"))
    result["plan"] = plan.model_dump()
    session = CrewSession(service, plan, emit)
    if plan.decision == "refuse":
        return {**result, "status": "refused", "reason": plan.reason}
    execute_plan(session, model_factory)
    try:
        review, experiment = review_result(session, model_factory("reviewer"))
    except ReviewValidationError as error:
        result["review_repair_attempts"] = 1
        review, experiment = review_result(session, model_factory("review_repair"), str(error))
    paths = write_report(
        directory / "report",
        review,
        experiment,
        session.state["evidence"],
        result["mode"],
        evidence_index=service.index,
    )
    return {**result, **paths, "status": "completed", "experiment_id": experiment["experiment_id"]}
