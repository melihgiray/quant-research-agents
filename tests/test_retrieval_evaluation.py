import pytest

from quant_research_agents.retrieval import EvidenceIndex
from quant_research_agents.retrieval_evaluation import evaluate_retrieval


def test_retrieval_metrics_have_correct_denominators():
    index = EvidenceIndex(
        [
            {"id": key, "title": word, "text": word, "source_url": "https://example.com"}
            for key, word in (("a", "alpha"), ("b", "beta"))
        ]
    )
    result = evaluate_retrieval(
        [
            {"id": "one", "query": "alpha", "relevant_ids": ["a", "b"]},
            {"id": "two", "query": "void", "relevant_ids": ["b"]},
            {"id": "three", "query": "unknown", "relevant_ids": []},
        ],
        index=index,
        k=1,
    )
    assert result["hit_rate_at_k"] == 0.5
    assert result["mean_recall_at_k"] == 0.25
    assert result["mrr_at_k"] == 0.5
    assert result["abstention_accuracy"] == 1


def test_missing_metric_group_stays_null_and_invalid_labels_fail():
    case = {"id": "one", "query": "momentum", "relevant_ids": ["momentum"]}
    assert evaluate_retrieval([case])["abstention_accuracy"] is None
    with pytest.raises(ValueError, match="corpus"):
        evaluate_retrieval([{**case, "relevant_ids": ["invented"]}])
    with pytest.raises(ValueError, match="unique"):
        evaluate_retrieval([case, case])


def test_precision_penalizes_empty_ranks_and_ndcg_discounts_lower_hits():
    import math

    index = EvidenceIndex(
        [
            {"id": key, "title": "alpha", "text": "alpha", "source_url": "https://example.com"}
            for key in ("a", "b")
        ]
    )
    cases = [{"id": "rank-two", "query": "alpha", "relevant_ids": ["b"]}]
    result = evaluate_retrieval(cases, index=index, k=3)
    assert result["results"][0]["retrieved_ids"] == ["a", "b"]
    assert result["mean_precision_at_k"] == pytest.approx(1 / 3)
    assert result["ndcg_at_k"] == pytest.approx(1 / math.log2(3))
    assert result["mrr_at_k"] == 0.5
    abstaining = evaluate_retrieval(cases, index=index, k=3, min_score=1000)
    assert abstaining["mean_precision_at_k"] == 0
    assert abstaining["ndcg_at_k"] == 0


def test_duplicate_relevance_labels_rejected():
    with pytest.raises(ValueError, match="unique"):
        evaluate_retrieval(
            [{"id": "dup", "query": "momentum", "relevant_ids": ["momentum", "momentum"]}]
        )
