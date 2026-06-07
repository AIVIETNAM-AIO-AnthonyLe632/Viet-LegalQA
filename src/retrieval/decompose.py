"""Query decomposition for multi-target legal questions.

Some legal questions bundle several independent information needs, e.g.

    "Nhà đầu tư nước ngoài có được thành lập công ty logistics không
     và cần những giấy phép gì?"

…which contains (1) foreign-ownership rules, (2) company formation, and
(3) sector licensing. No amount of re-ranking a single retrieval fixes this —
the retriever must fetch evidence for *each* sub-need. This module:

  1. Cheaply gates whether a query looks compound (avoid LLM cost on simple ones).
  2. Asks the LLM to split it into atomic sub-questions (returns the original
     unchanged if it is already atomic).
  3. Retrieves for each sub-question independently using any strategy callable.
  4. Round-robin merges the per-sub results (so every sub-topic is represented
     in the top-k, instead of one sub dominating).

It is the retrieval-side analogue of CoVe's claim decomposition on the
generation side: decompose → retrieve → merge in; extract → verify → assemble out.
"""
from __future__ import annotations

import hashlib
import time
from itertools import zip_longest
from typing import Callable

from langchain_core.documents import Document

# Conjunction markers that often join independent clauses in Vietnamese legal
# questions. " và " alone is too common (e.g. "quyền và nghĩa vụ"), so we also
# require the query to be reasonably long before treating it as compound.
_CONJUNCTIONS = (" và ", " đồng thời ", " cũng như ", " kèm theo ", " bên cạnh đó ")
_MIN_COMPOUND_WORDS = 12
_MAX_SUB = 3


def is_compound(query: str, analysis=None) -> bool:
    """Cheap heuristic: does this query look like it bundles multiple needs?

    Conservative on purpose — a false negative just means we retrieve normally;
    a false positive only costs one extra LLM call (the decomposer returns a
    single item for atomic queries, so we fall back to normal retrieval anyway).
    """
    q = f" {query.lower().strip()} "
    if query.count("?") >= 2:
        return True
    n_words = len(query.split())
    if n_words >= _MIN_COMPOUND_WORDS and any(c in q for c in _CONJUNCTIONS):
        return True
    # Three or more distinct extracted entities is a strong multi-target signal.
    ents = getattr(analysis, "entities", None) or [] if analysis is not None else []
    if len(ents) >= 3 and n_words >= _MIN_COMPOUND_WORDS:
        return True
    return False


_DECOMPOSE_SYSTEM = (
    "Bạn là chuyên gia phân tích câu hỏi pháp lý tiếng Việt. "
    "Tách câu hỏi thành các câu hỏi con độc lập, mỗi câu hỏi con hỏi về MỘT vấn đề "
    "duy nhất và có thể được trả lời riêng. "
    "QUAN TRỌNG: giữ nguyên trong MỖI câu hỏi con mọi ràng buộc pháp lý liên quan — "
    "số hiệu văn bản (ví dụ 'Nghị định 100/2019/NĐ-CP'), số điều/khoản, ngày tháng, "
    "mốc thời gian/hiệu lực, và tên các bên. Ví dụ: 'Theo Nghị định X, A và B?' phải "
    "tách thành 'Theo Nghị định X, A?' và 'Theo Nghị định X, B?' (không được làm mất 'Nghị định X'). "
    "Nếu câu hỏi đã là một vấn đề duy nhất, trả về đúng một câu hỏi con là chính câu hỏi gốc. "
    "Chỉ trả về JSON."
)


def decompose_query(query: str, max_sub: int = _MAX_SUB) -> list[str]:
    """Split a compound query into atomic sub-questions via the LLM.

    Returns a list of 1..max_sub sub-questions. Returns [query] on any failure
    (decomposition must never break retrieval).
    """
    try:
        from pydantic import BaseModel, Field
        from src.llm import get_llm

        class _Subs(BaseModel):
            sub_questions: list[str] = Field(
                ..., description=f"Tối đa {max_sub} câu hỏi con độc lập"
            )

        llm    = get_llm().with_structured_output(_Subs)
        result = llm.invoke([
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user", "content": (
                f"Câu hỏi: {query}\n\n"
                f"Tách thành tối đa {max_sub} câu hỏi con độc lập."
            )},
        ])
        subs = [s.strip() for s in result.sub_questions if s and s.strip()]
        return subs[:max_sub] if subs else [query]
    except Exception as exc:
        print(f"[decompose] failed, using original query: {exc}")
        return [query]


def _doc_key(doc: Document) -> str:
    """Stable dedup key for a retrieved doc.

    Prefer doc_id+chunk_index, but fall back to a content hash when doc_id is
    missing — otherwise every doc with absent metadata collapses to the same
    "_0" key and distinct documents get wrongly deduplicated away.
    """
    did = doc.metadata.get("doc_id")
    if did:
        return f"{did}_{doc.metadata.get('chunk_index', 0)}"
    return "h:" + hashlib.md5((doc.page_content or "").encode("utf-8")).hexdigest()


def _merge_round_robin(
    sub_results: list[list[Document]], k: int
) -> list[Document]:
    """Interleave per-sub-question results (rank-0 of each, then rank-1, …),
    deduplicating until k unique docs are collected. This keeps every
    sub-question represented rather than letting one sub fill all k slots."""
    merged: list[Document] = []
    seen:   set[str]       = set()
    for tier in zip_longest(*sub_results):
        for doc in tier:
            if doc is None:
                continue
            key = _doc_key(doc)
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
            if len(merged) >= k:
                return merged
    return merged


def decompose_retrieve(
    query: str,
    retrieve_fn: Callable[..., list[Document]],
    k: int = 5,
    analysis=None,
    max_sub: int = _MAX_SUB,
    trace: list | None = None,
) -> list[Document]:
    """Decompose-retrieve-merge wrapper around any retrieval strategy.

    Parameters
    ----------
    query        : the user (or rewritten) query.
    retrieve_fn  : callable(query: str, k: int) -> list[Document]. Any strategy
                   (dense/hybrid/reranker/graph/ppr) composes here unchanged.
    k            : number of documents to return.
    analysis     : optional query-understanding result (for the compound gate).
    max_sub      : max sub-questions to split into.
    trace        : optional mutable trace list.

    If the query is not compound (or decomposition yields a single sub), this is
    exactly `retrieve_fn(query, k=k)` — zero added cost beyond the cheap gate.
    """
    if not is_compound(query, analysis):
        return retrieve_fn(query, k=k)

    t0   = time.perf_counter()
    subs = decompose_query(query, max_sub=max_sub)
    decomp_ms = round((time.perf_counter() - t0) * 1000, 1)

    if len(subs) < 2:
        if trace is not None:
            trace.append({
                "icon": "🧩", "label": "Query decomposition",
                "detail": "query is atomic — no decomposition",
                "latency_ms": decomp_ms,   # the LLM split still cost time
            })
        return retrieve_fn(query, k=k)

    # Over-fetch per sub so the round-robin merge has enough unique docs to reach k.
    # Isolate per-sub failures: keep successful sub-results; if ALL fail, fall
    # back to a single normal retrieval rather than propagating the error.
    per_sub = max(2, (k // len(subs)) + 2)
    sub_results: list[list[Document]] = []
    n_failed = 0
    for s in subs:
        try:
            sub_results.append(retrieve_fn(s, k=per_sub))
        except Exception as exc:
            n_failed += 1
            print(f"[decompose] sub-retrieval failed for {s[:50]!r}: {exc}")

    if not any(sub_results):
        if trace is not None:
            trace.append({
                "icon": "🧩", "label": "Query decomposition",
                "detail": f"{len(subs)} subs but all retrievals failed — fell back to normal retrieval",
                "latency_ms": decomp_ms,
            })
        return retrieve_fn(query, k=k)

    merged = _merge_round_robin(sub_results, k)
    if not merged:
        return retrieve_fn(query, k=k)

    if trace is not None:
        fail_note = f" ({n_failed} sub-retrieval(s) failed)" if n_failed else ""
        trace.append({
            "icon": "🧩", "label": "Query decomposition",
            "detail": (
                f"{len(subs)} sub-questions → {len(merged)} merged docs{fail_note}  ::  "
                + " | ".join(s[:40] for s in subs)
            ),
            "latency_ms": decomp_ms,
        })
    return merged
