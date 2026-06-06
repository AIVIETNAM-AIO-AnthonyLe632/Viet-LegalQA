"""Parent-document retrieval: retrieve at chunk level, serve at Điều level.

Architecture
------------
Vietnamese legal documents follow a strict hierarchy:

    Văn bản (Document)
      └─ Chương (Chapter)
           └─ Điều (Article)    ← the natural unit of legal meaning
                └─ Khoản (Clause)
                     └─ Điểm (Point)

Chunks are split at ~1000 chars for retrieval precision, but a single Khoản
or Điểm chunk presented to the LLM lacks all the context of its parent Điều.
This module "lifts" each retrieved chunk back to its full Điều.

Algorithm (for each retrieved chunk):
  1. Fetch all chunks for the same doc_id from Chroma (cached per doc_id).
  2. Scan *backward* from the chunk's position to find the Điều header.
  3. Scan *forward* from that header until the next Điều header starts.
  4. Merge and truncate to max_chars; label with parent_dieu metadata.
  5. Deduplicate: if two retrieved chunks belong to the same Điều, emit only one.

Chunks that don't belong to any Điều (preamble, signature blocks, etc.) are
returned as-is.

Performance
-----------
Chroma `collection.get(where={"doc_id": ...})` is fast for our schema
(indexed metadata field).  An LRU cache of up to 200 doc_ids keeps repeated
lookups within a session free.

No schema changes needed — works on the existing Chroma collection.
"""
from __future__ import annotations

import re
from collections import OrderedDict

from langchain_core.documents import Document

# Matches "Điều 5", "Điều 12a", "ĐIỀU 3" — only at start of line or paragraph
_RE_DIEU = re.compile(
    r'(?:^|\n)\s*(?:Điều|ĐIỀU)\s+(\d+[a-zđ]?)\b',
    re.IGNORECASE,
)

# Module-level LRU cache (persists across requests)
_DOC_CHUNK_CACHE: OrderedDict[str, list[Document]] = OrderedDict()
_CACHE_MAX = 200   # evict oldest doc_id after 200 unique documents


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _dieu_num(text: str) -> str | None:
    """
    Return the Điều number if this chunk's text begins a new article.
    Only inspects the first 500 chars (headers are always near the start).
    Returns the number lowercased for stable comparison ("5a" == "5A").
    """
    m = _RE_DIEU.search(text[:500])
    return m.group(1).lower() if m else None


def _fetch_doc_chunks(store, doc_id: str) -> list[Document]:
    """
    Return all chunks for `doc_id`, sorted by chunk_index, with LRU caching.
    Uses the underlying chromadb Collection.get() for reliable metadata filtering.
    """
    if doc_id in _DOC_CHUNK_CACHE:
        _DOC_CHUNK_CACHE.move_to_end(doc_id)
        return _DOC_CHUNK_CACHE[doc_id]

    raw = store._collection.get(
        where={"doc_id": {"$eq": doc_id}},
        include=["documents", "metadatas"],
        limit=200,      # hard cap: no legal document has >200 chunks at 1K chars
    )

    chunks = [
        Document(page_content=txt, metadata=meta)
        for txt, meta in zip(
            raw.get("documents", []),
            raw.get("metadatas",  []),
        )
    ]
    chunks.sort(key=lambda c: c.metadata.get("chunk_index", 0))

    _DOC_CHUNK_CACHE[doc_id] = chunks
    _DOC_CHUNK_CACHE.move_to_end(doc_id)
    if len(_DOC_CHUNK_CACHE) > _CACHE_MAX:
        _DOC_CHUNK_CACHE.popitem(last=False)   # evict oldest

    return chunks


def _dieu_boundary(chunks: list[Document], pos: int) -> tuple[int, int]:
    """
    Given sorted chunks and the list position of a retrieved chunk, return
    the (start, end) slice that covers the complete Điều it belongs to.

    Backward scan: find the most recent Điều header at or before pos.
    Forward scan:  stop at the first chunk that starts a DIFFERENT Điều.
    """
    # Step 1 — find the Điều header that "owns" this chunk
    start = 0
    for i in range(pos, -1, -1):
        if _dieu_num(chunks[i].page_content) is not None:
            start = i
            break

    anchor = _dieu_num(chunks[start].page_content)

    # Step 2 — find the start of the NEXT article
    end = len(chunks)
    for i in range(start + 1, len(chunks)):
        d = _dieu_num(chunks[i].page_content)
        if d is not None and d != anchor:
            end = i
            break

    return start, end


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def expand_to_parent_dieu(
    retrieved: list[Document],
    store,
    max_chars: int = 4000,
    trace: list | None = None,
) -> list[Document]:
    """
    Replace each retrieved chunk with the full text of its parent Điều.

    Parameters
    ----------
    retrieved : list[Document]
        Small chunks returned by the retrieval stage.
    store : langchain_chroma.Chroma
        The Chroma vector store used to fetch sibling chunks.
    max_chars : int
        Maximum characters for one merged parent document (hard truncation).
    trace : list | None
        Optional mutable list; a trace step is appended if provided.

    Returns
    -------
    list[Document]
        Điều-level documents, deduplicated.
        Falls back to the original chunk on any error.
    """
    import time
    t0 = time.perf_counter()

    results: list[Document] = []
    seen_parents: set[str] = set()
    n_expanded = 0

    for chunk in retrieved:
        doc_id = chunk.metadata.get("doc_id", "")
        ci     = int(chunk.metadata.get("chunk_index", 0))

        # No doc_id — can't look up siblings; keep original
        if not doc_id:
            _keep(results, seen_parents, chunk, f"__nokey__{ci}")
            continue

        try:
            all_chunks = _fetch_doc_chunks(store, doc_id)
            if not all_chunks:
                _keep(results, seen_parents, chunk, f"{doc_id}__{ci}")
                continue

            # Map chunk_index value → position in the sorted list
            idx_map = {c.metadata.get("chunk_index", j): j
                       for j, c in enumerate(all_chunks)}
            pos = idx_map.get(ci, 0)

            start, end = _dieu_boundary(all_chunks, pos)
            parent_key  = f"{doc_id}__{start}__{end}"

            if parent_key in seen_parents:
                continue    # already included this Điều
            seen_parents.add(parent_key)

            merged = "\n\n".join(
                c.page_content for c in all_chunks[start:end]
            )[:max_chars]

            dieu_label = _dieu_num(all_chunks[start].page_content) or "?"
            results.append(Document(
                page_content=merged,
                metadata={
                    **chunk.metadata,
                    "parent_dieu":      f"Điều {dieu_label}",
                    "is_parent":        True,
                    "n_chunks_merged":  end - start,
                },
            ))
            n_expanded += 1

        except Exception as exc:
            print(f"[parent] expand failed for doc={doc_id}: {exc}")
            _keep(results, seen_parents, chunk, f"{doc_id}__{ci}")

    if trace is not None:
        trace.append({
            "icon":       "📄",
            "label":      "Parent-doc expansion",
            "detail":     (
                f"{n_expanded}/{len(retrieved)} chunks expanded to Điều-level "
                f"({len(results)} unique articles in context)"
            ),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        })

    return results


def _keep(
    results: list[Document],
    seen: set[str],
    doc: Document,
    key: str,
) -> None:
    """Add doc to results if key not already seen."""
    if key not in seen:
        seen.add(key)
        results.append(doc)
