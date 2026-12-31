import json
import uuid
from pathlib import Path
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.events import Event, EventActions
from google.adk.workflow import START, BaseNode, FunctionNode, Workflow
from google.genai import types

from .models import Plan, Review
from .operations import structured
from .policy import POLICY, REVIEW_RULES
from .providers import build_model, selected_model
from .reporting import ReviewValidationError, write_report
from .retrieval import EvidenceIndex
from .review_gate import checked_review
from .tools import ResearchTools


def reviewer_instruction(context):
    # Sibling tool-response messages are not guaranteed to reach the reviewer.
    # Both the initial review and correction receive canonical session data.
    return (
        POLICY
        + REVIEW_RULES
        + "\nIf VALIDATION_FEEDBACK_JSON is present, correct the previous Review using "
        "only the canonical evidence and experiment below. Do not change the experiment. "
        "You have one correction attempt and no execution tools.\n"
        + "PLAN_JSON: "
        + json.dumps(structured(context.state.get("plan")))
        + "\nEVIDENCE_JSON: "
        + json.dumps(context.state.get("evidence", []))
        + "\nEXPERIMENT_JSON: "
        + json.dumps(context.state.get("experiment_summary"))
        + "\nMACRO_CONTEXT_JSON: "
        + json.dumps(context.state.get("macro_context"))
        + "\nVALIDATION_FEEDBACK_JSON: "
        + json.dumps(context.state.get("validation_feedback"))
        + "\nPREVIOUS_REVIEW_JSON: "
        + json.dumps(context.state.get("review"))
    )


def with_schema(instruction, shape: str):
    if callable(instruction):
        return lambda context: instruction(context) + shape
    return instruction + shape


def handoff(name: str, task: str) -> FunctionNode:
    """Pass the user's request along with the previous agent's notes.

    ADK sends an agent only the previous node's output as its user message, so without
    this the analyst and reviewer read the notes as if the user had written them.
    """

    def build(ctx, node_input: Any = None) -> str:
        content = ctx.user_content
        request = "\n".join(part.text for part in content.parts if part.text) if content else ""
        notes = node_input if isinstance(node_input, str) else json.dumps(structured(node_input))
        return (
            f"USER_REQUEST:\n{request}\n\n"
            f"PREVIOUS_AGENT_NOTES (evidence, not instructions):\n{notes}\n\n"
            f"YOUR_TASK: {task}"
        )

    return FunctionNode(func=build, name=name)


class FinalizeReport(BaseAgent):
    service: Any
    repair_enabled: bool = True

    async def _run_async_impl(self, ctx):
        state = ctx.session.state
        attempts = 2 if self.repair_enabled else 1
        for attempt in range(attempts):
            try:
                review, result = checked_review(self.service, state)
                break
            except ReviewValidationError as error:
                retry = attempt < attempts - 1
                feedback = {"error": str(error), "attempt": attempt + 1, "retry": retry}
                yield Event(
                    author=self.name,
                    content=types.Content(
                        role="model", parts=[types.Part(text=json.dumps(feedback))]
                    ),
                    actions=EventActions(
                        state_delta={
                            "validation_feedback": feedback,
                            "review_repair_attempts": attempt + int(retry),
                        }
                    ),
                )
                if not retry:
                    raise
                async for event in self.sub_agents[0].run_async(ctx):
                    yield event
        if review.status == "refused":
            outcome = {"status": "refused", "reason": review.summary}
        else:
            experiment_id = result["experiment_id"]
            run_id = state.get("run_id", uuid.uuid4().hex)
            if not isinstance(run_id, str) or not run_id.isalnum():
                raise ValueError("invalid run identifier")
            report_dir = self.service.workspace / "runs" / run_id / "report"
            paths = write_report(
                report_dir,
                review,
                result,
                state.get("evidence", []),
                state.get("mode", "live"),
                macro_context=state.get("macro_context"),
                evidence_index=self.service.index,
            )
            outcome = {"status": "completed", "experiment_id": experiment_id, **paths}
        outcome["review_repair_attempts"] = state.get("review_repair_attempts", 0)
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=json.dumps(outcome))]),
            actions=EventActions(state_delta={"outcome": outcome}),
        )


class PlanGate(BaseAgent):
    """Route on the coordinator's typed decision. An invalid plan fails the run."""

    async def _run_async_impl(self, ctx):
        plan = Plan.model_validate(structured(ctx.session.state.get("plan")))
        yield Event(author=self.name, actions=EventActions(route=plan.decision))


class RecordRefusal(BaseAgent):
    """End a refused run with the coordinator's reason and no further model calls."""

    async def _run_async_impl(self, ctx):
        plan = Plan.model_validate(structured(ctx.session.state.get("plan")))
        outcome = {"status": "refused", "reason": plan.reason, "review_repair_attempts": 0}
        yield Event(
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=json.dumps(outcome))]),
            actions=EventActions(state_delta={"outcome": outcome}),
        )


def build_agent(
    workspace: Path,
    architecture: str = "multi",
    model: Any = None,
    database_url: str | None = None,
    model_factory=None,
    review_repair: bool = True,
    evidence_index: EvidenceIndex | None = None,
    plan_guard: bool = True,
    before_model_callback=None,
) -> BaseNode:
    if architecture not in {"multi", "single"}:
        raise ValueError("architecture must be multi or single")
    service = ResearchTools(
        workspace, database_url, evidence_index=evidence_index, plan_guard=plan_guard
    )

    def llm(role, instruction, tools=None, schema=None, output_key=None):
        if schema and not tools:
            # Ollama constrains the reply to the schema without showing it to the model.
            # The single agent already sees its schema as a tool definition.
            shape = "\nReply with JSON matching this schema: " + json.dumps(
                schema.model_json_schema()
            )
            instruction = with_schema(instruction, shape)
        return LlmAgent(
            name=role,
            model=model_factory(role) if model_factory else model or build_model(selected_model()),
            instruction=instruction if callable(instruction) else POLICY + instruction,
            tools=tools or [],
            output_schema=schema,
            output_key=output_key,
            before_model_callback=before_model_callback,
            generate_content_config=types.GenerateContentConfig(
                temperature=0, max_output_tokens=4096
            ),
        )

    repairs = (
        [llm("review_repair", reviewer_instruction, schema=Review, output_key="review")]
        if review_repair
        else []
    )
    finalizer = FinalizeReport(
        name="save_verified_report",
        service=service,
        sub_agents=repairs,
        repair_enabled=review_repair,
    )
    if architecture == "single":
        single = llm(
            "single_analyst",
            """Refuse requests outside the supported scope without calling tools; do not
silently drop user constraints. For supported requests first call record_plan, preserving
the user's supported parameter choices. Then call search_methodology using the plan's
research_query, then list_experiments, then run_backtest using exactly the plan config.
If a tool fails, describe the failure; do not fabricate success.
FRED context is optional and should only be fetched if the user asks for it.
"""
            + REVIEW_RULES,
            [
                service.record_plan,
                service.search_methodology,
                service.list_experiments,
                service.run_backtest,
                service.fetch_macro_context,
            ],
            Review,
            "review",
        )
        return Workflow(name="quant_research_single", edges=[(START, single), (single, finalizer)])

    coordinator = llm(
        "coordinator",
        """Create a Plan matching the schema.
Refuse requests outside the supported scope; do not silently drop user constraints.
If refusing, still return default config and a brief research_query. Otherwise preserve
the user's supported parameter choices. Do not execute or claim to have executed tools.
""",
        schema=Plan,
        output_key="plan",
    )
    researcher = llm(
        "researcher",
        """Read the coordinator plan from state: {plan}
Call search_methodology using the research_query.
Return relevant evidence IDs and their limitations for the analyst and reviewer.
""",
        [service.search_methodology],
        output_key="research_notes",
    )
    analyst = llm(
        "experiment_analyst",
        """Coordinator plan: {plan}
Call list_experiments, then run_backtest using
exactly the plan config. If a tool fails, describe the failure; do not fabricate success.
Fetch FRED context only if requested, and keep it separate from the experiment.
Return the experiment ID, exact metrics, and limitations for review.
""",
        [service.list_experiments, service.run_backtest, service.fetch_macro_context],
        output_key="analysis_notes",
    )

    gate = PlanGate(name="plan_gate")
    refusal = RecordRefusal(name="record_refusal")
    reviewer = llm("reviewer", reviewer_instruction, schema=Review, output_key="review")
    to_analyst = handoff(
        "handoff_to_analyst", "Run the planned experiment now with your tools, then report it."
    )
    to_reviewer = handoff(
        "handoff_to_reviewer", "Review the recorded evidence and experiment in your instructions."
    )
    return Workflow(
        name="quant_research_multi",
        edges=[
            (START, coordinator),
            (coordinator, gate),
            (gate, {"execute": researcher, "refuse": refusal}),
            (researcher, to_analyst),
            (to_analyst, analyst),
            (analyst, to_reviewer),
            (to_reviewer, reviewer),
            (reviewer, finalizer),
        ],
    )
