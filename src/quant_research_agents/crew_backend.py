"""CrewAI runner components. Import in the separate CrewAI environment."""

from crewai import Agent, Crew, Task

from .models import Plan
from .policy import POLICY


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
