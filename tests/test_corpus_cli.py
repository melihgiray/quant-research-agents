import json
import sys
from pathlib import Path

import pytest

from quant_research_agents.cli import main


def invoke(workspace, capsys, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["quant-agents", "--workspace", str(workspace), *args])
    assert main() == 0
    return json.loads(capsys.readouterr().out)


def test_search_registered_snapshot(tmp_path, capsys, monkeypatch):
    note = {
        "id": "costs",
        "title": "Costs",
        "source_url": "local://docs/costs",
        "text": "Trading fees",
    }
    path = tmp_path / "notes.json"
    path.write_text(json.dumps([note]))

    def run(*args):
        return invoke(tmp_path, capsys, monkeypatch, *args)

    saved = run("import-corpus", str(path))
    path.unlink()
    assert run("corpora") == [saved]
    hits = run("search", "fees", "--corpus-id", saved["corpus_sha256"])
    assert hits["documents"][0]["id"] == "costs"
    with pytest.raises(SystemExit) as exc:
        run("search", "fees", "--corpus", str(path), "--corpus-id", saved["corpus_sha256"])
    assert exc.value.code == 2


@pytest.mark.parametrize("architecture", ["single", "multi"])
def test_registered_corpus_reaches_adk_tools_report_and_replay(
    tmp_path, capsys, monkeypatch, architecture
):
    path = tmp_path / "notes.json"
    doc = {
        "id": "custom-execution",
        "title": "Costs",
        "source_url": "local://docs/execution",
        "text": "Momentum execution incurs transaction costs.",
    }
    path.write_text(json.dumps([doc]))

    def run(*args):
        return invoke(tmp_path, capsys, monkeypatch, *args)

    digest = run("import-corpus", str(path))["corpus_sha256"]
    result = run("demo", "--architecture", architecture, "--corpus-id", digest)
    assert result["provenance"]["corpus_sha256"] == digest
    report = json.loads(Path(result["json"]).read_text())
    assert report["review"]["citations"] == [doc["id"]]
    assert run("verify", result["json"], "--corpus-id", digest)["status"] == "verified"
