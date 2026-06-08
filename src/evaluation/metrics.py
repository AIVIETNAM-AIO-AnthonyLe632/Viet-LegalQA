"""Retrieval and generation evaluation metrics."""
from __future__ import annotations

import math
from typing import Any


def _unique_nonempty(ids: list[str]) -> list[str]:
    """Return non-empty string IDs, preserving first occurrence order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in ids:
        doc_id = str(raw)
        if not doc_id or doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(doc_id)
    return out


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> float:
    """Fraction of relevant docs found in the top-k retrieved."""
    retrieved_ids = _unique_nonempty(retrieved_ids)
    relevant_ids = _unique_nonempty(relevant_ids)
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for rid in relevant_ids if rid in top_k)
    return hits / len(relevant_ids)


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at k."""
    retrieved_ids = _unique_nonempty(retrieved_ids)
    relevant_ids = _unique_nonempty(relevant_ids)
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, doc_id in enumerate(retrieved_ids[:k])
        if doc_id in relevant_set
    )
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(relevant_ids), k)))
    return dcg / ideal if ideal > 0 else 0.0


def average_precision(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Mean Average Precision for a single query."""
    retrieved_ids = _unique_nonempty(retrieved_ids)
    relevant_ids = _unique_nonempty(relevant_ids)
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    hits, total = 0, 0.0
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in relevant_set:
            hits += 1
            total += hits / rank
    return total / len(relevant_ids)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 10) -> float:
    """Mean Reciprocal Rank — reciprocal of the rank of the first relevant doc in top-k.
    Rewards strategies that put *a* relevant document near the top of the ranking,
    even if total recall is low.  Complement to nDCG (which rewards full coverage).
    """
    retrieved_ids = _unique_nonempty(retrieved_ids)
    relevant_ids = _unique_nonempty(relevant_ids)
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids[:k], 1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int = 5) -> float:
    """Fraction of the top-k retrieved documents that are relevant.
    Unlike Recall@k, this penalises returning too many irrelevant docs.
    """
    retrieved_ids = _unique_nonempty(retrieved_ids)
    relevant_ids = _unique_nonempty(relevant_ids)
    if not relevant_ids or k == 0:
        return 0.0
    top_k = retrieved_ids[:k]
    relevant_set = set(relevant_ids)
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return hits / k


def aggregate_metrics(per_query: list[dict[str, float]]) -> dict[str, float]:
    """Average per-query metric dicts into a single summary dict."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {k: sum(q[k] for q in per_query) / len(per_query) for k in keys}


def compute_ragas_metrics(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> dict[str, Any]:
    """Run RAGAS evaluation (ragas >= 0.2 API). Returns a dict of metric name → avg score."""
    try:
        from ragas import evaluate, EvaluationDataset
        from ragas.dataset_schema import SingleTurnSample

        # Metric imports differ across ragas minor versions — try both names
        try:
            from ragas.metrics import Faithfulness, ResponseRelevancy
        except ImportError:
            from ragas.metrics import Faithfulness
            from ragas.metrics import AnswerRelevancy as ResponseRelevancy  # type: ignore[no-redef]

        base_metrics: list[Any] = [Faithfulness(), ResponseRelevancy()]
        ref_metrics:  list[Any] = []
        try:
            from ragas.metrics import AnswerCorrectness
            ref_metrics.append(AnswerCorrectness())
        except ImportError:
            pass
        try:
            from ragas.metrics import LLMContextPrecisionWithReference
            ref_metrics.append(LLMContextPrecisionWithReference())
        except ImportError:
            try:
                from ragas.metrics import ContextPrecision
                ref_metrics.append(ContextPrecision())
            except ImportError:
                pass

        rows = list(zip(questions, answers, contexts, ground_truths))

        all_samples = [
            SingleTurnSample(user_input=q, response=a, retrieved_contexts=c)
            for q, a, c, _ in rows
        ]
        scores = evaluate(EvaluationDataset(samples=all_samples), metrics=base_metrics) \
            .to_pandas().mean(numeric_only=True).to_dict()

        # Reference-dependent metrics (e.g. AnswerCorrectness) need a non-null
        # `reference` on every row in the dataset — run them only on the subset
        # of samples that actually carry an answer_ground_truth.
        ref_rows = [(q, a, c, gt) for q, a, c, gt in rows if gt]
        if ref_metrics and ref_rows:
            ref_samples = [
                SingleTurnSample(user_input=q, response=a, retrieved_contexts=c, reference=gt)
                for q, a, c, gt in ref_rows
            ]
            ref_scores = evaluate(EvaluationDataset(samples=ref_samples), metrics=ref_metrics) \
                .to_pandas().mean(numeric_only=True).to_dict()
            scores.update(ref_scores)

        return scores
    except Exception as e:
        return {"ragas_error": str(e)}
