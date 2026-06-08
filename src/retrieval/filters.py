"""Metadata filtering & temporal/citation helpers shared across retrievers.

Why this module exists
----------------------
The query-understanding stage already extracts strong, auditable signals —
document-number citations and temporal constraints — but historically they were
dropped before retrieval (intent routing only looked at multi_hop/temporal/else,
and temporal queries fell through to a plain hybrid search with no date/status
filter). This module is where those signals get turned into actual filtering.

Two consumers, one matcher
--------------------------
* Dense search filters natively through Chroma's ``where`` clause.
* BM25 (a custom bm25s index) has no native filtering, so it post-filters its
  candidates with :func:`matches_filter`, which implements the same operator
  semantics as Chroma — keeping the two arms of hybrid search consistent.

Safety principle (learned from the English-edge-type bug)
---------------------------------------------------------
A hard equality filter on values we cannot verify against the live store risks
silently matching *zero* documents and degrading retrieval without any signal.
So temporal handling (:func:`apply_temporal`) is a post-filter with a guaranteed
fallback: if the filter would empty the result set it keeps the unfiltered
results and records *why* in the trace, instead of returning nothing.
"""
from __future__ import annotations

import re
from typing import Callable

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Generic Chroma-compatible metadata matcher (used to post-filter BM25)
# ---------------------------------------------------------------------------

def matches_filter(meta: dict, flt: dict | None) -> bool:
    """Return True if ``meta`` satisfies a Chroma-style ``where`` filter.

    Supports the operators we actually emit: ``$and``/``$or`` boolean groups,
    and per-field ``$eq``/``$ne``/``$in``/``$nin``/``$gt``/``$gte``/``$lt``/``$lte``.
    A bare scalar value is treated as implicit equality (same as Chroma).
    Unknown operators fail closed (no match) rather than silently passing.
    """
    if not flt:
        return True
    for key, cond in flt.items():
        if key == "$and":
            if not all(matches_filter(meta, sub) for sub in cond):
                return False
        elif key == "$or":
            if not any(matches_filter(meta, sub) for sub in cond):
                return False
        else:
            value = meta.get(key)
            if isinstance(cond, dict):
                if not _matches_ops(value, cond):
                    return False
            elif value != cond:
                return False
    return True


def _matches_ops(value, cond: dict) -> bool:
    for op, target in cond.items():
        if op == "$eq":
            if value != target:
                return False
        elif op == "$ne":
            if value == target:
                return False
        elif op == "$in":
            if value not in target:
                return False
        elif op == "$nin":
            if value in target:
                return False
        elif op in ("$gt", "$gte", "$lt", "$lte"):
            if value is None:
                return False
            try:
                if op == "$gt" and not value > target:
                    return False
                if op == "$gte" and not value >= target:
                    return False
                if op == "$lt" and not value < target:
                    return False
                if op == "$lte" and not value <= target:
                    return False
            except TypeError:
                return False
        else:
            return False  # unknown operator → fail closed
    return True


def dedup_docs(*doc_lists: list[Document], k: int | None = None) -> list[Document]:
    """Concatenate document lists, drop duplicates by doc_id+chunk_index, keep order.

    Earlier lists win on ties, so callers can pass higher-priority results first
    (e.g. exact citation hits before semantic hits)."""
    seen: set[str] = set()
    out: list[Document] = []
    for lst in doc_lists:
        for d in lst:
            key = f"{d.metadata.get('doc_id', '')}_{d.metadata.get('chunk_index', 0)}"
            if key not in seen:
                seen.add(key)
                out.append(d)
    return out[:k] if k else out


# ---------------------------------------------------------------------------
# Citation helpers (citation-first routing)
# ---------------------------------------------------------------------------

# Document numbers: 100/2019/NĐ-CP, 01/2020/TT-BCA, 52/2014/QH13
_RE_DOC_NUMBER = re.compile(r"\b\d+/\d{4}/[A-ZĐ][A-ZĐ0-9\-]*\b")


def has_doc_number(text: str) -> bool:
    """True if `text` contains an explicit document number (số hiệu).

    Used to route retrieval: queries naming a specific văn bản need BM25 (dense
    embeddings can't match a citation number), while purely conceptual queries
    retrieve better from dense alone — BM25 keyword noise hurts them (see the
    citation-vs-topic benchmark split)."""
    return bool(_RE_DOC_NUMBER.search(text or ""))


def doc_number_citations(citations: list[str] | None) -> list[str]:
    """Filter analysis.citations down to explicit document numbers.

    Structural refs ("Điều 5", "Khoản 2") and bare type+year ("Luật 2020") are
    excluded — only a full số hiệu is precise enough to anchor an exact lookup."""
    out: list[str] = []
    for c in citations or []:
        if _RE_DOC_NUMBER.search(c):
            out.append(c)
    return out


# ---------------------------------------------------------------------------
# Temporal helpers (status + issue/effective year)
# ---------------------------------------------------------------------------

# Substring keywords matched (case-insensitively) against the `status`
# (tinh_trang_hieu_luc) field. Substring rather than exact-equality so we are
# robust to the live store's exact wording, which we cannot introspect here.
_EFFECTIVE_KWS = ("còn hiệu lực", "có hiệu lực", "đang áp dụng", "hiện hành")
_EXPIRED_KWS = ("hết hiệu lực", "bãi bỏ", "thay thế", "không còn")

_RE_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def _year_of(date_str) -> int | None:
    if not date_str:
        return None
    m = _RE_YEAR.search(str(date_str))
    return int(m.group(0)) if m else None


def _doc_year(meta: dict) -> int | None:
    """Best-available year for the document (effective date preferred)."""
    return _year_of(meta.get("effective_date")) or _year_of(meta.get("issue_date"))


def _status_matches(meta: dict, keywords: tuple[str, ...]) -> bool:
    status = str(meta.get("status", "")).lower()
    if not status:
        return False
    return any(kw in status for kw in keywords)


def temporal_predicate(temporal: dict | None) -> Callable[[dict], bool] | None:
    """Build a metadata->bool predicate from an extracted temporal constraint.

    Returns None when the constraint carries nothing we can filter on (e.g. a
    bare year mention with no before/after/effective qualifier), so callers fall
    back to plain semantic retrieval rather than guessing."""
    if not temporal:
        return None

    constraint = temporal.get("constraint")
    years = temporal.get("years") or []
    preds: list[Callable[[dict], bool]] = []

    if constraint == "effective":
        preds.append(lambda m: _status_matches(m, _EFFECTIVE_KWS))
    elif constraint == "expired":
        preds.append(lambda m: _status_matches(m, _EXPIRED_KWS))

    if years and constraint in ("after", "from"):
        lo = min(years)
        preds.append(lambda m: (_doc_year(m) or -1) >= lo)
    elif years and constraint == "before":
        hi = max(years)
        preds.append(lambda m: (_doc_year(m) or 10**9) <= hi)

    if not preds:
        return None
    return lambda m: all(p(m) for p in preds)


def apply_temporal(
    docs: list[Document],
    temporal: dict | None,
    k: int | None = None,
    trace: list | None = None,
) -> list[Document]:
    """Post-filter retrieved docs by a temporal constraint, with a safe fallback.

    If the predicate matches nothing we keep the (unfiltered) semantic results
    and flag it in the trace — a legal QA system returning *some* dated results
    the user can judge beats returning an empty answer from an over-strict, and
    possibly mis-specified, filter."""
    pred = temporal_predicate(temporal)
    if pred is None:
        return docs[:k] if k else docs

    label = (temporal or {}).get("constraint") or temporal
    kept = [d for d in docs if pred(d.metadata)]

    if kept:
        if trace is not None:
            trace.append({
                "icon": "📅", "label": "Temporal filter",
                "detail": f"{len(kept)}/{len(docs)} docs match [{label}]",
                "latency_ms": 0.0,
            })
        return kept[:k] if k else kept

    if trace is not None:
        trace.append({
            "icon": "⚠️", "label": "Temporal filter",
            "detail": f"0/{len(docs)} matched [{label}] — kept unfiltered to avoid empty result",
            "latency_ms": 0.0,
        })
    return docs[:k] if k else docs


# ---------------------------------------------------------------------------
# Scope / authority-aware reranking (multi-criteria)
# ---------------------------------------------------------------------------
# A general question ("đi tù có được hưởng bảo hiểm không?") should be answered
# from general-scope law (Luật/Nghị định), not a special-population circular
# (e.g. BHXH for Công an nhân dân). The CrossEncoder ranks by topical relevance
# only, so a narrow special-population doc can outrank the general one. This adds
# a small, query-aware adjustment to the reranker score to prefer general scope —
# but ONLY when the query itself isn't about that special population.
#
# Conservative + flag-gated: weights are small (logit units) so they reorder
# near-ties / clear scope mismatches without overriding a clearly-more-relevant
# doc. They SHOULD be validated on the gold set before being trusted.
ENABLE_SCOPE_RERANK = True
_SPECIAL_POP = (
    "công an", "quân đội", "sĩ quan", "hạ sĩ quan", "chiến sĩ", "quân nhân",
    "cơ yếu", "biên phòng", "lực lượng vũ trang",
)
_GENERAL_AUTH = ("quốc hội", "chính phủ", "ủy ban thường vụ quốc hội")
_SPECIAL_PENALTY = 1.5   # demote a special-population doc for a general query
_GENERAL_BONUS   = 0.5   # mild preference for general national authority


def scope_authority_score(query: str, meta: dict) -> float:
    """Adjustment (logit units) added to a doc's reranker score for scope fit."""
    if not ENABLE_SCOPE_RERANK:
        return 0.0
    q     = (query or "").lower()
    title = str((meta or {}).get("title", "")).lower()
    auth  = str((meta or {}).get("authority", "")).lower()
    adj = 0.0
    # Special-population document, but the query is NOT about that population →
    # it's the wrong-scope answer for a general question → demote.
    if any(s in title for s in _SPECIAL_POP) and not any(s in q for s in _SPECIAL_POP):
        adj -= _SPECIAL_PENALTY
    # Mild preference for general national authority (Luật / Nghị định).
    if any(a in auth for a in _GENERAL_AUTH):
        adj += _GENERAL_BONUS
    return adj


def scope_authority_reorder(query, docs):
    """Stable-reorder reranked Documents by (rerank_score + scope adjustment).

    Stable + small weights → only changes ordering for near-ties or clear
    scope mismatches; a clearly-more-relevant doc keeps its place. No-op when
    ENABLE_SCOPE_RERANK is False or scores are absent.
    """
    if not ENABLE_SCOPE_RERANK or not docs:
        return docs

    def _key(d):
        m = getattr(d, "metadata", None) or (d.get("metadata") if isinstance(d, dict) else {}) or {}
        base = float(m.get("rerank_score", 0.0) or 0.0)
        return base + scope_authority_score(query, m)

    return sorted(docs, key=_key, reverse=True)
