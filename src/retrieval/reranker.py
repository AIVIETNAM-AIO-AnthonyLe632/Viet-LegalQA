"""CrossEncoder reranker for re-scoring retrieved documents."""
from __future__ import annotations

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


_DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
_cached: dict[str, CrossEncoder] = {}


def _get_model(model_name: str) -> CrossEncoder:
    if model_name not in _cached:
        _cached[model_name] = CrossEncoder(model_name)
    return _cached[model_name]


def rerank(
    query: str,
    docs: list[Document],
    k: int = 5,
    model_name: str = _DEFAULT_MODEL,
) -> list[Document]:
    """Re-score docs with a CrossEncoder and return top-k.

    The CrossEncoder relevance score for each returned doc is attached as
    `metadata["rerank_score"]` (a float; higher = more relevant). Previously
    these scores were computed and then discarded — exposing them lets
    downstream stages reuse the strongest relevance signal we have for
    retrieval-confidence scoring, confidence-based abstention, routing, and
    CoVe evidence selection, instead of recomputing or guessing.
    """
    if not docs:
        return []
    model = _get_model(model_name)
    pairs = [(query, doc.page_content) for doc in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: float(x[0]), reverse=True)
    out: list[Document] = []
    for score, doc in ranked[:k]:
        doc.metadata["rerank_score"] = float(score)
        out.append(doc)
    return out