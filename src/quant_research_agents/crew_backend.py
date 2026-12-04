"""CrewAI runner components. Import in the separate CrewAI environment."""

import json
import uuid

from crewai import Agent, Crew, Task

from .crew_tools import CrewSession
from .models import Plan, Review
from .operations import ResearchOperations
from .policy import POLICY, REVIEW_RULES
from .reporting import write_report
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


def review_result(session, llm):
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
    output = Crew(agents=[agent], tasks=[task], tracing=False, cache=False).kickoff(
        inputs={"records": json.dumps(records)}
    )
    session.state["review"] = output.pydantic.model_dump() if output.pydantic else output.raw
    return checked_review(session.service, session.state)


def run_crew(request, workspace, model_factory, *, mode="injected"):
    run_id = uuid.uuid4().hex
    plan = plan_request(request, model_factory("coordinator"))
    session = CrewSession(ResearchOperations(workspace), plan)
    result = {
        "framework": "crewai",
        "run_id": run_id,
        "architecture": "multi",
        "mode": mode,
        "plan": plan.model_dump(),
    }
    if plan.decision == "refuse":
        return {**result, "status": "refused", "reason": plan.reason}
    execute_plan(session, model_factory)
    review, experiment = review_result(session, model_factory("reviewer"))
    paths = write_report(
        workspace / "runs" / run_id / "report", review, experiment, session.state["evidence"], mode
    )
    return {**result, **paths, "status": "completed", "experiment_id": experiment["experiment_id"]}
