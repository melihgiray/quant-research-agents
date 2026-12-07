import json

import pytest

from quant_research_agents.corpus_registry import CorpusRegistry


def note(identifier, text="Momentum and transaction costs"):
    return {
        "id": identifier,
        "title": identifier,
        "source_url": "local://docs/" + identifier,
        "text": text,
    }


def test_snapshot_survives_source_edits_and_reordered_import(tmp_path):
    source = tmp_path / "notes.json"
    registry = CorpusRegistry(tmp_path)
    documents = [note("a"), note("b")]
    source.write_text(json.dumps(documents))
    original = registry.register(source)
    source.write_text(json.dumps(documents[::-1], indent=2))
    assert registry.register(source).corpus_sha256 == original.corpus_sha256
    source.write_text("[]")
    assert registry.list() == [original.describe()]
    assert registry.load(original.corpus_sha256).search("momentum") == original.search("momentum")


def test_invalid_or_modified_snapshot_is_rejected(tmp_path):
    source = tmp_path / "notes.json"
    registry = CorpusRegistry(tmp_path)
    with pytest.raises(ValueError, match="64-character"):
        registry.load("../outside")
    with pytest.raises(ValueError, match="unknown corpus"):
        registry.load("0" * 64)
    source.write_text(json.dumps([note("a")]))
    identifier = registry.register(source).corpus_sha256
    (registry.root / f"{identifier}.json").write_text(json.dumps([note("b")]))
    with pytest.raises(ValueError, match="fingerprint"):
        registry.register(source)


def test_diff_reports_document_ids_and_edited_fields(tmp_path):
    source = tmp_path / "source.json"
    registry = CorpusRegistry(tmp_path)

    def save(docs):
        source.write_text(json.dumps(docs))
        return registry.register(source).corpus_sha256

    left = save([note("a"), note("b"), note("c")])
    right = save([{**note("c", "Revised"), "title": "New title"}, note("a"), note("d")])
    assert registry.compare(left, right) == {
        "left": left,
        "right": right,
        "added": ["d"],
        "removed": ["b"],
        "changed_fields": {"c": ["title", "text"]},
        "unchanged_count": 1,
    }
