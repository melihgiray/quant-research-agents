from quant_research_agents.retrieval import EvidenceIndex
from quant_research_agents.retrieval_comparison import compare_retrieval


def test_threshold_comparison_exposes_recall_abstention_tradeoff():
    index = EvidenceIndex(
        [{"id": "a", "title": "alpha", "text": "alpha", "source_url": "https://example.com"}]
    )
    cases = [
        {"id": "answerable", "query": "alpha", "relevant_ids": ["a"]},
        {"id": "distractor", "query": "alpha irrelevant", "relevant_ids": []},
    ]
    result = compare_retrieval(cases, index, right_min_score=1000)
    assert result["delta_right_minus_left"]["mean_recall_at_k"] == -1
    assert result["delta_right_minus_left"]["abstention_accuracy"] == 1
    assert [row["outcome"] for row in result["queries"]] == ["regressed", "improved"]
    assert result["left"]["corpus_sha256"] == result["right"]["corpus_sha256"]


def test_identical_settings_have_no_invented_improvement():
    result = compare_retrieval([{"id": "q", "query": "momentum", "relevant_ids": ["momentum"]}])
    assert all(value in (0, None) for value in result["delta_right_minus_left"].values())
    assert result["queries"][0]["outcome"] == "unchanged"
