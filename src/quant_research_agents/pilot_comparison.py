"""Compare recorded behavior on matched offline framework cases."""

import re

from .evidence import content_digest


def _index(pilot, architecture):
    if pilot["mode"] != "offline-integration" or pilot["schema_version"] not in (1, 2):
        raise ValueError("expected a supported offline pilot")
    if pilot["schema_version"] == 2 and not re.fullmatch(
        r"[a-f0-9]{64}", str(pilot.get("corpus_sha256"))
    ):
        raise ValueError("pilot requires a valid corpus fingerprint")
    if pilot["cases_sha256"] != content_digest(pilot["cases"]):
        raise ValueError("pilot case fingerprint mismatch")
    cases = {case["id"]: case for case in pilot["cases"]}
    if not cases or len(cases) != len(pilot["cases"]):
        raise ValueError("pilot cases must be nonempty and unique")
    entries = {}
    for entry in pilot["entries"]:
        if entry["architecture"] != architecture:
            continue
        key = entry["case_id"]
        if key in entries or key not in cases or entry["trial"] != 1:
            raise ValueError("unexpected or duplicate pilot attempt")
        run = entry.get("run")
        if run is not None and (
            run["model_origin"] not in {"scripted", "injected"}
            or run["framework"] != pilot["framework"]
            or run["architecture"] != architecture
            or run["request"] != cases[key]["prompt"]
        ):
            raise ValueError("pilot run origin or case identity mismatch")
        if run is not None and pilot["schema_version"] == 2:
            if run.get("provenance", {}).get("corpus_sha256") != pilot["corpus_sha256"]:
                raise ValueError("pilot run corpus fingerprint mismatch")
        entries[key] = entry
    return cases, entries


def compare_pilots(left, right, architecture="multi"):
    cases, first = _index(left, architecture)
    _, second = _index(right, architecture)
    if left["cases_sha256"] != right["cases_sha256"] or left["framework"] == right["framework"]:
        raise ValueError("select different frameworks using identical cases")
    if left["schema_version"] != right["schema_version"] or left.get("corpus_sha256") != right.get(
        "corpus_sha256"
    ):
        raise ValueError("select pilots with matching corpus fingerprints and schema versions")
    rows = []
    for key, case in cases.items():
        a, b = first.get(key), second.get(key)
        status = "missing"
        ids = []
        if a is not None and b is not None:
            runs = [a.get("run") or {}, b.get("run") or {}]
            ids = [run.get("experiment_id") for run in runs]
            status = "failed"
            if all(entry.get("automated_pass") is True for entry in (a, b)) and all(
                run.get("status") == case["expected_status"] for run in runs
            ):
                if case["expected_status"] == "completed" and ids[0] and ids[0] == ids[1]:
                    status = "matched"
                elif case["expected_status"] == "refused" and ids == [None, None]:
                    status = "matched"
                else:
                    status = "different"
        rows.append({"case_id": key, "status": status, "experiment_ids": ids})
    return {
        "mode": "offline-integration",
        "frameworks": [left["framework"], right["framework"]],
        "architecture": architecture,
        "cases_sha256": left["cases_sha256"],
        "corpus_sha256": left.get("corpus_sha256"),
        "cases": rows,
        "all_matched": all(r["status"] == "matched" for r in rows),
        "scope": "Recorded fixture outcomes and deterministic experiment identity.",
    }
