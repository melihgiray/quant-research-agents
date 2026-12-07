import json
import sys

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
