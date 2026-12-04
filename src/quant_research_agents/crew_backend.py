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
