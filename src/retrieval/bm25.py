"""BM25 retrieval wrapper."""
from __future__ import annotations

from langchain_core.documents import Document
from src.indexing.bm25_index import BM25Index


def bm25_search(
    index: BM25Index,
    query: str,
    k: int = 10,
    metadata_filter: dict | None = None,
) -> list[Document]:
    """Top-k BM25 hits, optionally restricted to a metadata filter.

    The bm25s index has no native filtering, so when a filter is supplied we
    over-fetch and post-filter with the same operator semantics Chroma applies
    to the dense arm — without this, a filtered hybrid query would leak
    out-of-filter BM25 documents into the RRF fusion."""
    if not metadata_filter:
        return index.search(query, k=k)

    from src.retrieval.filters import matches_filter

    raw = index.search(query, k=max(k * 5, 50))
    filtered = [d for d in raw if matches_filter(d.metadata, metadata_filter)]
    return filtered[:k]