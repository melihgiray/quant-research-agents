import pytest

from quant_research_agents.retrieval import EvidenceIndex


def note(**updates):
    return {
        "id": "one",
        "title": "Momentum",
        "text": "Momentum method",
        "source_url": "https://example.com/method",
        **updates,
    }


def test_corpus_fingerprint_is_order_independent_and_content_sensitive():
    a, b = note(), note(id="two", text="Volatility method")
    assert EvidenceIndex([a, b]).corpus_sha256 == EvidenceIndex([b, a]).corpus_sha256
    assert EvidenceIndex([a]).corpus_sha256 != EvidenceIndex([note(text="Changed")]).corpus_sha256


def test_returned_evidence_cannot_mutate_index():
    index = EvidenceIndex([note()])
    hit = index.search("momentum")[0]
    assert len(hit["content_sha256"]) == 64
    hit["text"] = "overwritten"
    index.documents[0]["id"] = "changed"
    assert index.search("momentum")[0]["text"] == "Momentum method"
    assert index.search("momentum")[0]["id"] == "one"


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "file:///secret",
        "https://name:password@example.com",
        "local://docs/../secret",
    ],
)
def test_corpus_rejects_unsafe_source_references(url):
    with pytest.raises(ValueError):
        EvidenceIndex([note(source_url=url)])


def test_duplicate_document_ids_rejected_and_empty_index_abstains():
    with pytest.raises(ValueError, match="unique"):
        EvidenceIndex([note(), note()])
    assert EvidenceIndex([]).search("momentum") == []


def test_load_local_corpus_never_fetches_sources(tmp_path, monkeypatch):
    import json
    import socket

    def forbid_network(*args, **kwargs):
        raise AssertionError("unexpected network call")

    monkeypatch.setattr(socket, "create_connection", forbid_network)
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps([note()]))
    index = EvidenceIndex.from_file(path)
    assert index.search("momentum")[0]["id"] == "one"
    assert index.describe()["documents"] == 1
    for raw in ({"documents": [note()]}, [], [note()] * 1001):
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match="1 to 1000"):
            EvidenceIndex.from_file(path)


def test_search_filters_preserve_corpus_scores_and_abstain():
    index = EvidenceIndex([note(), note(id="two", text="Momentum costs execution")])
    full = index.search("momentum")
    filtered = index.search("momentum", document_ids=["two"])
    assert filtered == [hit for hit in full if hit["id"] == "two"]
    assert index.search("momentum", document_ids=[]) == []
    assert index.search("momentum", min_score=1000) == []
    with pytest.raises(ValueError, match="filters"):
        index.search("momentum", document_ids=["missing"])


@pytest.mark.parametrize(
    "options",
    [
        {"limit": True},
        {"limit": 1.5},
        {"min_score": float("nan")},
        {"min_score": -1},
        {"min_score": True},
    ],
)
def test_invalid_search_controls_are_rejected(options):
    with pytest.raises(ValueError):
        EvidenceIndex().search("momentum", **options)
