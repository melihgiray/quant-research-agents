"""Development case files shipped with installed distributions."""

import json
from pathlib import Path

_CASES = Path(__file__).with_name("cases")
AGENT_CASES = _CASES / "cases.json"
RETRIEVAL_CASES = _CASES / "retrieval_cases.json"
PILOT_CASE_IDS = ("higher-cost", "real-data-required")


def pilot_cases():
    catalog = {case["id"]: case for case in json.loads(AGENT_CASES.read_text())}
    return [catalog[identifier] for identifier in PILOT_CASE_IDS]
