"""Reciprocal Rank Fusion (RRF) hybrid retrieval: BM25 + dense."""
from __future__ import annotations

from configs import config
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.indexing.bm25_index import BM25Index
from src.retrieval.bm25 import bm25_search
from src.retrieval.dense import dense_search


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank + 1)


def hybrid_search(
    store: Chroma,
    bm25_index: BM25Index,
    query: str,
    k: int = 10,
    bm25_k: int | None = None,
    dense_k: int | None = None,
    rrf_k: int | None = None,
    metadata_filter: dict | None = None,
    trace: list | None = None,
) -> list[Document]:
    """
    Fuse BM25 and dense results via RRF.
    Returns top-k unique documents ranked by combined score.

    bm25_k/dense_k/rrf_k default to configs/config.yaml (single source of truth)
    when not passed — so the candidate-pool width is controlled in ONE place
    instead of diverging between the function defaults and the config file.
    """
    bm25_k = config.retrieval.bm25_k if bm25_k is None else bm25_k
    dense_k = config.retrieval.dense_k if dense_k is None else dense_k
    rrf_k = config.retrieval.rrf_k if rrf_k is None else rrf_k

    bm25_results = bm25_search(bm25_index, query, k=bm25_k, metadata_filter=metadata_filter)
    dense_results = dense_search(store, query, k=dense_k, metadata_filter=metadata_filter)

    if trace is not None:
        trace.append({"icon": "📖", "label": "BM25 search", "detail": f"{len(bm25_results)} candidates (keyword)"})
        trace.append({"icon": "🔍", "label": "Dense search", "detail": f"{len(dense_results)} candidates (semantic)"})

    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(bm25_results):
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank, rrf_k)
        doc_map[key] = doc

    for rank, doc in enumerate(dense_results):
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank, rrf_k)
        doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    result = [doc_map[key] for key, _ in ranked[:k]]

    if trace is not None:
        trace.append({"icon": "🔀", "label": "RRF fusion", "detail": f"{len(scores)} unique candidates → top {len(result)} docs"})

    return result