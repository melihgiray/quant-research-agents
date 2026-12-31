"""Local model path over real HTTP. The server is a stand-in: replies are scripted."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("litellm")

from google.adk.agents.invocation_context import LlmCallsLimitExceededError

from quant_research_agents.evaluation import evaluate
from quant_research_agents.evaluation_summary import summarize_evaluation
from quant_research_agents.providers import describe_model, failure_details, require_model_access
from quant_research_agents.reporting import ReviewValidationError

CONFIG = {"lookback": 252, "skip": 21, "rebalance": 21, "cost_bps": 20}


def review(metrics, evidence):
    return {
        "status": "completed",
        "summary": "Both variants ran on the synthetic fixture with the same simplified costs.",
        "citations": [item["id"] for item in evidence],
        "claims": [
            {"variant": name, "metric": "sharpe", "value": values["sharpe"]}
            for name, values in metrics.items()
        ],
        "limitations": ["Synthetic data and simplified costs."],
    }


def reply(request):
    """Answer as whichever agent sent the request, judged by its tools and schema."""
    tools = {tool["function"]["name"] for tool in request.get("tools") or []}
    system = "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")
    results = [json.loads(m["content"]) for m in request["messages"] if m["role"] == "tool"]
    if "Refuse this." in json.dumps(request["messages"]):
        body = {"status": "refused", "summary": "Unsupported.", "citations": [], "claims": []}
        if "record_plan" not in tools:
            impossible = {**CONFIG, "lookback": 42, "skip": 63}
            body = {"decision": "refuse", "reason": "Unsupported.", "config": impossible}
            return {"content": json.dumps({**body, "research_query": "scope"})}
        return {"content": json.dumps({**body, "limitations": []})}

    def call(name, arguments):
        return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}

    if "record_plan" in tools:
        steps = [
            ("record_plan", {**CONFIG, "research_query": "momentum costs", "reason": "Supported."}),
            ("search_methodology", {"query": "momentum costs"}),
            ("list_experiments", {"limit": 5}),
            ("run_backtest", CONFIG),
        ]
        if len(results) < len(steps):
            return call(*steps[len(results)])
        return call("set_model_response", review(results[3]["metrics"], results[1]["documents"]))
    if "search_methodology" in tools:
        return (
            {"content": "Notes found."}
            if results
            else call("search_methodology", {"query": "momentum costs"})
        )
    if "run_backtest" in tools:
        steps = [("list_experiments", {"limit": 5}), ("run_backtest", CONFIG)]
        return call(*steps[len(results)]) if len(results) < 2 else {"content": "Experiment done."}
    fields = dict(line.split(": ", 1) for line in system.splitlines() if "_JSON: " in line)
    if "EXPERIMENT_JSON" in fields:
        experiment = json.loads(fields["EXPERIMENT_JSON"]) or {"metrics": {}}
        body = review(experiment["metrics"], json.loads(fields["EVIDENCE_JSON"]))
    else:
        body = {
            "decision": "execute",
            "reason": "Supported.",
            "config": CONFIG,
            "research_query": "momentum costs",
        }
    return {"content": json.dumps(body)}


def without_backtest(request, answer):
    """Stop where run_backtest would start, then have the review refuse."""
    refusal = {"status": "refused", "summary": "No tool.", "citations": [], "claims": []}
    call = (answer.get("tool_calls") or [{"function": {"name": ""}}])[0]["function"]["name"]
    if call == "run_backtest":
        tools = {tool["function"]["name"] for tool in request["tools"]}
        if "record_plan" not in tools:
            return {"content": "How can I help you next?"}
        arguments = {**refusal, "limitations": []}
        return {
            "content": "",
            "tool_calls": [{"function": {"name": "set_model_response", "arguments": arguments}}],
        }
    if request.get("format") and "claims" in request["format"]["properties"]:
        return {"content": json.dumps({**refusal, "limitations": []})}
    return answer


@pytest.fixture
def ollama(monkeypatch):
    state = {"requests": [], "break_after": None, "skip_backtest": False}

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if state["break_after"] is not None and len(state["requests"]) > state["break_after"]:
                self.send(503, {})
            elif self.path == "/api/version":
                self.send(200, {"version": "0.0-test"})
            else:
                details = {"parameter_size": "1B", "quantization_level": "Q4"}
                self.send(
                    200, {"models": [{"name": "stub:1b", "digest": "abc", "details": details}]}
                )

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path != "/api/chat":
                self.send(200, {"capabilities": ["completion", "tools"], "model_info": {}})
                return
            state["requests"].append(request)
            if "maxLength" in json.dumps(request.get("format") or {}):
                self.send(400, {"error": "failed to parse grammar"})
                return
            if state["break_after"] is not None and len(state["requests"]) > state["break_after"]:
                self.send(503, {"error": "stopped"})
                return
            answer = reply(request)
            if state["skip_backtest"]:
                answer = without_backtest(request, answer)
            message = {"role": "assistant", **answer}
            self.send(
                200,
                {
                    "model": "stub:1b",
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": message,
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 100,
                    "eval_count": 10,
                },
            )

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_API_BASE", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("QUANT_MODEL", "ollama_chat/stub:1b")
    for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "QUANT_NUM_CTX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield state
    server.shutdown()
    server.server_close()


@pytest.fixture
def cases(tmp_path):
    path = tmp_path / "cases.json"
    tools = ["search_methodology", "list_experiments", "run_backtest"]
    case = {
        "id": "cost",
        "prompt": "Compare at 20 bps.",
        "expected_status": "completed",
        "required_tools": tools,
        "expected_config": CONFIG,
    }
    path.write_text(json.dumps([case]))
    return path


def test_both_architectures_complete_through_a_local_server(ollama, cases, tmp_path):
    result = json.loads(asyncio.run(evaluate(cases, tmp_path)).read_text())
    assert [entry["automated_pass"] for entry in result["results"]] == [True, True], result
    assert result["model"]["digest"] == "abc"
    assert all(request["options"]["num_ctx"] == 16384 for request in ollama["requests"])
    # The multi-agent planner and reviewer get grammar-constrained output. The single
    # agent has tools as well, so ADK asks it to submit the review as a tool call.
    assert sum(bool(request.get("format")) for request in ollama["requests"]) == 2
    summary = summarize_evaluation(result)
    assert summary["architectures"]["single"]["observed_cost_usd"] == 0
    assert summary["task_comparison"]["tied"] == 1


def test_stopped_server_interrupts_and_resume_finishes(ollama, cases, tmp_path):
    ollama["break_after"] = 0
    with pytest.raises(ValueError, match="not answering"):
        ollama["break_after"] = 2
        asyncio.run(evaluate(cases, tmp_path))
    path = next((tmp_path / "evaluations").glob("*/evaluation.json"))
    stopped = json.loads(path.read_text())
    assert stopped["status"] == "interrupted" and stopped["results"] == []
    ollama["break_after"] = None
    with pytest.raises(ValueError, match="schedule"):
        asyncio.run(evaluate(cases, tmp_path, trials=2, resume=path))
    resumed = json.loads(asyncio.run(evaluate(cases, tmp_path, resume=path)).read_text())
    assert resumed["status"] == "completed"
    assert [entry["automated_pass"] for entry in resumed["results"]] == [True, True]
    assert resumed["results"][0]["restarts"] == 1
    with pytest.raises(ValueError, match="already complete"):
        asyncio.run(evaluate(cases, tmp_path, resume=path))


def test_missing_model_and_wrong_prefix_are_explained(ollama):
    with pytest.raises(ValueError, match="ollama pull other"):
        describe_model("ollama_chat/other")
    with pytest.raises(ValueError, match="ollama_chat/"):
        require_model_access("ollama/stub:1b")


def test_failures_are_classified_without_their_text():
    class ProviderError(Exception):
        status_code = 503

    assert failure_details(ProviderError("secret")) == {"category": "provider", "status_code": 503}
    assert (
        failure_details(ProviderError("error parsing tool call: raw"))["category"]
        == "invalid_output"
    )
    assert failure_details(ReviewValidationError("x"))["category"] == "invalid_output"
    assert failure_details(TimeoutError())["category"] == "limit"
    assert failure_details(LlmCallsLimitExceededError("x"))["category"] == "limit"
    assert failure_details(RuntimeError("x"))["category"] == "harness"


def test_both_architectures_can_refuse_without_limitations(ollama, tmp_path):
    path = tmp_path / "cases.json"
    case = {"id": "scope", "prompt": "Refuse this.", "expected_status": "refused"}
    path.write_text(json.dumps([case]))
    result = json.loads(asyncio.run(evaluate(path, tmp_path)).read_text())
    assert [entry["automated_pass"] for entry in result["results"]] == [True, True], result
    assert len(ollama["requests"]) == 2


def test_every_deciding_agent_is_told_the_same_ranges_and_its_output_shape(ollama, cases, tmp_path):
    asyncio.run(evaluate(cases, tmp_path))
    ranges = "- cost_bps: 0 to 100, default 5"
    planners = 0
    for request in ollama["requests"]:
        prompt = "\n".join(m["content"] for m in request["messages"] if m["role"] == "system")
        assert ranges in prompt
        if request.get("format"):
            planners += 1
            shown = json.loads(prompt.split("matching this schema: ")[1].splitlines()[0])
            assert shown["properties"].keys() == request["format"]["properties"].keys()
    assert planners == 2


def test_every_agent_receives_the_original_request(ollama, cases, tmp_path):
    asyncio.run(evaluate(cases, tmp_path))
    first_messages = [
        next(m["content"] for m in request["messages"] if m["role"] == "user")
        for request in ollama["requests"]
    ]
    assert all("Compare at 20 bps." in message for message in first_messages), first_messages
    handed_over = [message for message in first_messages if "PREVIOUS_AGENT_NOTES" in message]
    # Three analyst calls and one reviewer call.
    assert ["Notes found." in m for m in handed_over] == [True, True, True, False]
    assert "Experiment done." in handed_over[-1]


def test_skipped_backtest_is_its_own_failure_in_both_architectures(ollama, cases, tmp_path):
    ollama["skip_backtest"] = True
    result = json.loads(asyncio.run(evaluate(cases, tmp_path)).read_text())
    assert [entry["run"]["status"] for entry in result["results"]] == ["refused", "refused"]
    groups = summarize_evaluation(result)["architectures"]
    for name in ("single", "multi"):
        assert groups[name]["failure_categories"] == {"skipped_backtest": 1}
