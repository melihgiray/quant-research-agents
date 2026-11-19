"""Compare two retrieval settings on the exact same corpus and labeled queries."""

from .retrieval import EvidenceIndex
from .retrieval_evaluation import evaluate_retrieval


def compare_retrieval(
    cases: list[dict],
    index: EvidenceIndex | None = None,
    *,
    left_k: int = 3,
    right_k: int = 3,
    left_min_score: float = 0.0,
    right_min_score: float = 0.0,
) -> dict:
    index = index if index is not None else EvidenceIndex()
    left = evaluate_retrieval(cases, index, left_k, left_min_score)
    right = evaluate_retrieval(cases, index, right_k, right_min_score)
    metrics = (
        "hit_rate_at_k",
        "mean_recall_at_k",
        "mean_precision_at_k",
        "mrr_at_k",
        "ndcg_at_k",
        "abstention_accuracy",
    )
    changes = []
    for a, b in zip(left["results"], right["results"], strict=True):
        key = "ndcg" if a["relevant_ids"] else "correct_abstention"
        delta = float(b[key]) - float(a[key])
        changes.append(
            {
                "case_id": a["id"],
                "metric": key,
                "delta_right_minus_left": delta,
                "outcome": "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged",
                "left_ids": a["retrieved_ids"],
                "right_ids": b["retrieved_ids"],
            }
        )
    return {
        "mode": "retrieval-comparison",
        "corpus_sha256": index.corpus_sha256,
        "cases_sha256": left["cases_sha256"],
        "left": left,
        "right": right,
        "delta_right_minus_left": {
            key: right[key] - left[key]
            if left[key] is not None and right[key] is not None
            else None
            for key in metrics
        },
        "queries": changes,
        "limits": "Paired descriptive comparison on visible development queries. Different k values change the precision denominator; tuning on this set does not establish held-out quality.",
    }
