from copy import deepcopy

import pytest

from quant_research_agents.evidence import content_digest
from quant_research_agents.pilot_comparison import compare_pilots


def pilot(fw):
    case = {"id": "a", "prompt": "unsupported", "expected_status": "refused"}
    run = {
        "model_origin": "scripted",
        "framework": fw,
        "architecture": "multi",
        "request": "unsupported",
        "status": "refused",
    }
    return {
        "mode": "offline-integration",
        "schema_version": 1,
        "framework": fw,
        "cases": [case],
        "cases_sha256": content_digest([case]),
        "entries": [
            {
                "case_id": "a",
                "architecture": "multi",
                "trial": 1,
                "automated_pass": True,
                "run": run,
            }
        ],
    }


def test_pairing_preserves_missing_attempts_and_rejects_wrong_origin():
    a, b = pilot("adk"), pilot("crewai")
    assert compare_pilots(a, b)["all_matched"]
    empty = deepcopy(b)
    empty["entries"] = []
    assert compare_pilots(a, empty)["cases"][0]["status"] == "missing"
    b["entries"][0]["run"]["model_origin"] = "provider"
    with pytest.raises(ValueError, match="origin"):
        compare_pilots(a, b)


def test_versioned_pilots_require_same_corpus_in_runs_and_manifests():
    a, b = pilot("adk"), pilot("crewai")
    for report in (a, b):
        report.update(schema_version=2, corpus_sha256="a" * 64)
        report["entries"][0]["run"]["provenance"] = {"corpus_sha256": "a" * 64}
    assert compare_pilots(a, b)["corpus_sha256"] == "a" * 64
    b["corpus_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="run corpus"):
        compare_pilots(a, b)
    b["entries"][0]["run"]["provenance"]["corpus_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="matching corpus"):
        compare_pilots(a, b)
    with pytest.raises(ValueError, match="matching corpus"):
        compare_pilots(a, pilot("crewai"))
