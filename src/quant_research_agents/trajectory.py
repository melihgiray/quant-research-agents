"""Audit the successful tool exchanges behind a completed research report."""

import json
from pathlib import Path


def read_events(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("expected a trace event object")
            yield event


def matches_experiment(events, experiment: dict) -> bool:
    pending = []
    evidence = history = accepted = False
    target = experiment["experiment_id"]
    config = experiment["manifest"]["config"]
    for event in events:
        for call in event["calls"]:
            pending.append((call, evidence and history))
        for response in event["responses"]:
            candidates = [
                (i, call, ready)
                for i, (call, ready) in enumerate(pending)
                if call["name"] == response["name"]
                and (not call.get("id") or call["id"] == response.get("id"))
            ]
            if len(candidates) != 1:
                return False
            i, call, ready = candidates[0]
            pending.pop(i)
            data = response["response"]
            if data.get("status") != "ok":
                continue
            if call["name"] == "search_methodology" and data.get("documents"):
                evidence = True
            if call["name"] == "list_experiments" and isinstance(data.get("experiments"), list):
                history = True
            if call["name"] == "run_backtest":
                if (
                    not ready
                    or data.get("experiment_id") != target
                    or data.get("manifest", {}).get("config") != config
                    or call["args"] != config
                ):
                    return False
                accepted = True
    return accepted and not pending
