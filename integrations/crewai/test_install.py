"""Offline smoke test for the separate CrewAI environment."""

from crewai import Agent, BaseLLM, Crew, Task


class FixedAnswer(BaseLLM):
    def call(self, messages, **kwargs):
        return "Final Answer: ready"


def test_isolated_crew_can_finish_a_task():
    agent = Agent(
        role="Reader",
        goal="Read a test prompt",
        backstory="Local test agent.",
        llm=FixedAnswer(model="fixture"),
        allow_delegation=False,
    )
    task = Task(description="Report readiness.", expected_output="The word ready", agent=agent)
    output = Crew(agents=[agent], tasks=[task], tracing=False).kickoff()
    assert "ready" in output.raw
