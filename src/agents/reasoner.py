"""Grounded LLM reasoner for multi-issue Vietnamese legal questions.

Architecture (2026 revision)
-----------------------------
For a COMPOUND / reasoning question the pipeline is:

  1. Decompose       — split the question into legal sub-issues.
  2. Pre-retrieve    — for each sub-issue, retrieve dedicated evidence BEFORE
                       reasoning starts.  This eliminates the critical failure
                       mode where the LLM reasons with insufficient evidence,
                       hallucinates an answer, and never emits the "no basis"
                       signal that would trigger gap detection.
  3. Reason          — structured LLM pass returning _ReasoningResult:
                         { subissues: [{covered, provision, used_docs,
                                        analysis, conclusion}],
                           synthesis }
                       Coverage is read directly from the `covered` flags —
                       no fragile string-counting required.
  4. ReAct gap-fill  — any sub-issue where `covered=False` generates a
                       retrieval query (from its text + partial provision hint)
                       without an extra LLM call.  Fresh docs are merged and
                       the reasoning pass repeats (≤ MAX_RETRIEVAL_HOPS).

For atomic factual / citation questions it falls back to the fast single-shot
grounded generation (no extra LLM cost).

Grounding discipline: the reasoner reasons ONLY over the provided documents.
Uncovered sub-issues are flagged `covered=False` (not invented).  The answer
still flows through CoVe and the answer gate — the reasoner adds structured
*reasoning*, RAG remains the *grounding*.
"""
from __future__ import annotations

import json
from typing import Callable

from langchain_core.documents import Document

# Flip to False to always use single-shot generation (disables the reasoner).
ENABLE_REASONER = True

# Maximum number of extra retrieval hops the ReAct loop may take.
# Each hop = one retrieve_fn call per gap query + one reasoning pass.
MAX_RETRIEVAL_HOPS = 2

# Maximum fresh docs to add per gap-fill hop.
MAX_FRESH_DOCS_PER_HOP = 6

# Docs to retrieve per sub-issue during pre-retrieval (step 2).
PRE_RETRIEVE_K = 3

RetrieveFn = Callable[[str, int], list[Document]]

# Kept for the plain-text fallback path (coverage counting when structured
# output is unavailable).
_NO_BASIS_MARKER = "Không tìm thấy căn cứ"


# ---------------------------------------------------------------------------
# Structured output schema
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel as _BM, Field as _F

    class _SubIssue(_BM):
        """Reasoning result for one legal sub-issue."""
        issue:      str                                  # heading (copied from decomposition)
        covered:    bool = False                         # True = legal basis found in docs
        provision:  str  = ""                            # e.g. "Điều 12 khoản 2 Luật DN 2020"
        used_docs:  list[str] = _F(default_factory=list) # doc_ids of supporting documents
        analysis:   str  = ""                            # application of provision to facts
        conclusion: str  = ""                            # one-sentence conclusion

    class _ReasoningResult(_BM):
        """Full structured output of one reasoning pass."""
        subissues: list[_SubIssue] = _F(default_factory=list)
        synthesis: str = ""   # overall synthesised answer paragraph

    _STRUCTURED_AVAILABLE = True

except ImportError:
    _STRUCTURED_AVAILABLE = False
    _SubIssue = None           # type: ignore[assignment,misc]
    _ReasoningResult = None    # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_REASONER_SYSTEM_STRUCTURED = (
    "You are a Vietnamese legal reasoner. "
    "Answer USING ONLY the provided documents — do NOT rely on outside knowledge.\n\n"
    "Return structured JSON.  For EACH legal sub-issue fill in:\n"
    "  issue      — copy the sub-issue heading exactly as given\n"
    "  covered    — true if you found a legal basis in the documents, false otherwise\n"
    "  provision  — the most specific applicable provision "
    "(e.g. 'Điều 12 khoản 2 Luật Doanh nghiệp 2020'). Empty string if not covered.\n"
    "  used_docs  — list of doc_id strings of documents that directly support this "
    "sub-issue. Empty list if not covered.\n"
    "  analysis   — full Vietnamese reasoning: cite the provision, apply it to the "
    "question's specific facts, explain the outcome. If not covered, write exactly: "
    "'Không tìm thấy căn cứ trong tài liệu được cung cấp.'\n"
    "  conclusion — one-sentence Vietnamese conclusion for this sub-issue. Empty string "
    "if not covered.\n\n"
    "Also fill `synthesis` — a short paragraph summarising the overall answer.\n\n"
    "CRITICAL RULES:\n"
    "— If the documents do not address a sub-issue: set covered=false and do NOT "
    "invent a law, penalty, or obligation.\n"
    "— SCOPE: use the provision that matches the population in the question. A provision "
    "restricted to a special group (Công an nhân dân, quân đội, cán bộ công chức, a "
    "specific sector or địa phương) controls only for that group; do not generalise it "
    "to the general population, and vice versa.\n"
    "— LEGAL HIERARCHY: when Luật, Nghị định, and Thông tư all address the same issue, "
    "prefer the higher-authority source (Luật > Nghị định > Thông tư). If lower-level "
    "provisions implement or refine the Luật, cite both. If they conflict, flag the "
    "conflict explicitly ('mâu thuẫn với Luật') and apply the Luật.\n"
    "— TEMPORAL CONSISTENCY: a Nghị định, Thông tư, or Quyết định can only amend or "
    "implement a Luật that was ALREADY enacted at the time of issuance. If the document's "
    "'ban hành' date is BEFORE the Luật's effective date, an amendment relationship is "
    "impossible — set covered=false and note the temporal contradiction.\n"
    "— DOCUMENT NUMBERS: cite the 'số hiệu' field or the document's title. NEVER cite "
    "a bare integer (e.g. '169136') as a legal document number — that is an internal "
    "database identifier, not a legal reference.\n"
    "— Cite document numbers (số hiệu) in analysis and conclusion fields."
)

# Fallback prompt used when structured output fails (original plain-text path).
_REASONER_SYSTEM = (
    "You are a Vietnamese legal reasoner. Answer USING ONLY the provided "
    "documents — do not rely on outside knowledge. For EACH legal sub-issue: "
    "(a) state the applicable provision and cite its document number/title, "
    "(b) apply it to the specific facts in the question, (c) give a clear "
    "conclusion. If the documents do not cover a sub-issue, state "
    "'Không tìm thấy căn cứ trong tài liệu được cung cấp' for that issue and do "
    "NOT invent a rule. "
    "SCOPE: cite the provision that actually matches the population in the "
    "question — a provision restricted to a special group (Công an nhân dân, "
    "quân đội, cán bộ công chức, a specific ngành/địa phương) controls for that "
    "group, but do NOT generalise it to everyone else. State the provision's scope "
    "explicitly. "
    "LEGAL HIERARCHY: when Luật, Nghị định, and Thông tư address the same issue, "
    "prefer the higher-authority source (Luật > Nghị định > Thông tư) and note "
    "any implementation details or conflicts at lower levels. "
    "TEMPORAL CONSISTENCY: a Nghị định, Thông tư, or Quyết định can only amend a "
    "Luật that was already enacted at the time of its issuance. If the amending "
    "document's issuance date predates the Luật, the amendment is impossible — "
    "state the inconsistency and do NOT present it as a valid amendment. "
    "DOCUMENT NUMBERS: cite the 'số hiệu' field or the document title. NEVER cite "
    "a bare integer as a legal document number — that is a database identifier. "
    "After addressing all sub-issues, give a short synthesised conclusion. "
    "Answer in Vietnamese and cite document numbers throughout."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_context(docs: list[dict]) -> str:
    """Compact, citation-friendly rendering of the retrieved evidence."""
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.get("metadata", {}) or {}
        head_bits = [str(m[k]) for k in ("doc_type", "title") if m.get(k)]
        head = " — ".join(head_bits) if head_bits else (m.get("doc_id") or "unknown")
        attrs = []
        if m.get("doc_id"):
            did = str(m["doc_id"])
            # Vietnamese legal document numbers always contain "/" (e.g. "10/2019/NĐ-CP").
            # A pure integer is a database primary key — skip it to prevent the LLM
            # from citing "169136" as "Nghị định số 169136".  The title field already
            # carries the human-readable document name.
            if "/" in did or any(c.isalpha() for c in did):
                attrs.append(f"số hiệu: {did}")
        if m.get("issue_date"):  attrs.append(f"ban hành: {m['issue_date']}")
        if m.get("status"):      attrs.append(f"tình trạng: {m['status']}")
        if m.get("parent_dieu"): attrs.append(str(m["parent_dieu"]))
        header = f"[{i}] {head}" + (f"  ({' | '.join(attrs)})" if attrs else "")
        parts.append(f"{header}\n{d.get('page_content', '')}")
    return "\n\n".join(parts)


def _doc_to_dict(doc: Document) -> dict:
    return {"page_content": doc.page_content, "metadata": doc.metadata}


def _single_shot(question: str, docs: list[dict]) -> str:
    """The existing fast grounded generation (one LLM call)."""
    from src.tools.retrieval_tools import generate_answer_tool
    return generate_answer_tool.invoke({
        "query":     question,
        "docs_json": json.dumps(docs, ensure_ascii=False),
    })


def _format_reasoning_result(result: "_ReasoningResult", subs: list[str]) -> str:
    """Convert a structured _ReasoningResult to human-readable markdown.

    Produces the same ### heading / provision / analysis / conclusion structure
    the UI and downstream CoVe expect, generated deterministically from the
    structured data rather than being parsed out of free-form text.
    """
    lines: list[str] = []
    for i, si in enumerate(result.subissues, 1):
        heading = si.issue or (subs[i - 1] if i <= len(subs) else f"Vấn đề {i}")
        lines.append(f"### {i}. {heading}")
        lines.append("")
        if not si.covered:
            lines.append("Không tìm thấy căn cứ trong tài liệu được cung cấp.")
        else:
            if si.provision:
                lines.append(f"**Căn cứ pháp lý:** {si.provision}")
            if si.analysis:
                lines.append(si.analysis)
            if si.conclusion:
                lines.append(f"**Kết luận:** {si.conclusion}")
        lines.append("")

    if result.synthesis:
        lines.append("---")
        lines.append(f"**Kết luận tổng hợp:** {result.synthesis}")

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Pre-retrieval: fill sub-issue evidence gaps BEFORE the first reasoning pass
# ---------------------------------------------------------------------------

def _pretrieve_sub_issues(
    subs: list[str],
    existing_docs: list[dict],
    retrieve_fn: RetrieveFn,
    k_per_sub: int = PRE_RETRIEVE_K,
) -> list[dict]:
    """Retrieve dedicated evidence for each sub-issue BEFORE reasoning starts.

    This is the primary fix for the "hallucination-masks-gap" failure mode: if
    the first reasoning pass has sub-issue-specific evidence already in the
    pool, the LLM is far less likely to hallucinate an answer and more likely
    to correctly emit `covered=False` when the law is absent.

    Each sub-issue text is used directly as a retrieval query — it is already
    phrased as a focused legal concept by `decompose_query`.  Only docs not
    already present in `existing_docs` (by doc_id) are returned.
    """
    seen: set[str] = {
        str(d.get("metadata", {}).get("doc_id", "")) for d in existing_docs
    }
    fresh: list[dict] = []
    for sub in subs:
        try:
            hits = retrieve_fn(sub, k_per_sub)
            for doc in hits:
                did = str(doc.metadata.get("doc_id", ""))
                if did and did in seen:
                    continue
                fresh.append(_doc_to_dict(doc))
                if did:
                    seen.add(did)
        except Exception as exc:
            print(f"[reasoner] pre-retrieval for {sub!r} failed (skipped): {exc}")
    return fresh


# ---------------------------------------------------------------------------
# Core reasoning pass (structured output with plain-text fallback)
# ---------------------------------------------------------------------------

def _run_reasoning_pass(
    question: str,
    subs:     list[str],
    docs:     list[dict],
) -> "tuple[str, _ReasoningResult | None]":
    """One reasoning pass over the current evidence pool.

    Returns
    -------
    (text, result)
        text   — human-readable markdown answer (always a non-empty string on
                 success; callers must handle the empty case).
        result — _ReasoningResult when structured output succeeded; None when
                 the fallback plain-text path was used.  The caller uses this
                 to choose between deterministic coverage (structured) and
                 string-counting coverage (plain-text).
    """
    from src.llm import get_llm
    context   = _format_context(docs)
    sub_block = "\n".join(f"{i}. {s}" for i, s in enumerate(subs, 1))

    # ── Structured path (preferred) ──────────────────────────────────────────
    if _STRUCTURED_AVAILABLE:
        try:
            llm    = get_llm().with_structured_output(_ReasoningResult)
            result = llm.invoke([
                {"role": "system", "content": _REASONER_SYSTEM_STRUCTURED},
                {"role": "user",   "content": (
                    f"Câu hỏi/tình huống:\n{question}\n\n"
                    f"Các vấn đề pháp lý cần giải quyết:\n{sub_block}\n\n"
                    f"Tài liệu tham khảo:\n{context}\n\n"
                    "Hãy lập luận từng vấn đề và trả về kết quả theo cấu trúc JSON."
                )},
            ])
            text = _format_reasoning_result(result, subs)
            return text, result
        except Exception as exc:
            print(f"[reasoner] structured output failed, using plain text: {exc}")

    # ── Fallback: plain-text generation (original behaviour) ─────────────────
    resp = get_llm().invoke([
        {"role": "system", "content": _REASONER_SYSTEM},
        {"role": "user",   "content": (
            f"Câu hỏi/tình huống:\n{question}\n\n"
            f"Các vấn đề pháp lý cần giải quyết:\n{sub_block}\n\n"
            f"Tài liệu tham khảo:\n{context}\n\n"
            "Hãy lập luận từng vấn đề dựa trên tài liệu rồi đưa ra kết luận tổng hợp."
        )},
    ])
    return (resp.content or "").strip(), None


# ---------------------------------------------------------------------------
# Gap query generation (no extra LLM call)
# ---------------------------------------------------------------------------

def _gap_queries_from_result(result: "_ReasoningResult") -> list[str]:
    """Return retrieval queries for sub-issues the structured pass found uncovered.

    Prefers any partial `provision` hint the LLM started to fill in (even if
    it set covered=False) because a partial provision string ("Điều X Luật Y")
    tends to be a more precise retrieval anchor than the sub-issue text alone.
    Falls back to the sub-issue text itself.

    No extra LLM call required — the structured output already identifies which
    sub-issues are missing evidence.
    """
    queries: list[str] = []
    for si in result.subissues:
        if si.covered:
            continue
        q = (si.provision or si.issue).strip()
        if q:
            queries.append(q)
    return queries


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reason_and_answer(
    question:    str,
    docs:        list[dict],
    analysis     = None,
    retrieve_fn: RetrieveFn | None = None,
    trace:       list | None = None,
    coverage:    dict | None = None,
) -> str:
    """Produce a grounded answer, using the structured reasoner for compound
    questions and single-shot generation otherwise.

    Parameters
    ----------
    question     : original user question (not the rewritten query).
    docs         : already-retrieved evidence as list[dict].
    analysis     : optional QueryAnalysis (for compound gate).
    retrieve_fn  : optional callable(query, k) -> list[Document].
                   When supplied: pre-retrieves per-sub-issue docs before
                   reasoning, then drives the ReAct gap-fill loop
                   (≤ MAX_RETRIEVAL_HOPS extra passes).
    trace        : optional mutable trace list (same format as pipeline trace).
    coverage     : optional mutable dict populated with:
                     n_subissues, n_uncovered, n_covered, coverage_rate.
                   When structured output is available, coverage is
                   *deterministic* (from `covered` flags).  Otherwise it falls
                   back to string-counting on the plain-text answer.

    Never raises — any internal failure degrades gracefully to single-shot
    generation.
    """
    if not ENABLE_REASONER or not docs:
        return _single_shot(question, docs)

    try:
        from src.retrieval.decompose import is_compound, decompose_query
        import time

        # Atomic factual / citation question → fast path, no reasoning overhead.
        if not is_compound(question, analysis):
            return _single_shot(question, docs)

        subs = decompose_query(question)
        if len(subs) < 2:
            return _single_shot(question, docs)

        # ── Pre-retrieval: fill evidence gaps before first reasoning pass ────
        # Each sub-issue text is used as a targeted query so the first reasoning
        # pass has sub-issue-specific evidence.  Deduplication by doc_id means
        # this is a no-op when the upstream strategy (e.g. agentic with
        # decompose_retrieve) already retrieved sub-issue-specific docs.
        if retrieve_fn is not None:
            t_pre = time.perf_counter()
            fresh_pre = _pretrieve_sub_issues(subs, docs, retrieve_fn)
            if fresh_pre:
                docs = docs + fresh_pre
            if trace is not None:
                trace.append({
                    "icon": "📥",
                    "label": "Pre-retrieval (per sub-issue)",
                    "detail": (
                        f"{len(subs)} sub-issue queries → "
                        f"{len(fresh_pre)} new docs added "
                        f"({len(docs)} total in pool)"
                    ),
                    "latency_ms": round((time.perf_counter() - t_pre) * 1000, 1),
                })

        # ── Round 0: reason over the (pre-enriched) evidence pool ───────────
        t0 = time.perf_counter()
        text, result = _run_reasoning_pass(question, subs, docs)
        if trace is not None:
            mode = "structured" if result is not None else "plain-text"
            trace.append({
                "icon": "🧠",
                "label": "Reasoner pass 0",
                "detail": f"{len(docs)} docs, {len(subs)} sub-issues [{mode}]",
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            })

        # ── ReAct gap-fill loop ──────────────────────────────────────────────
        if retrieve_fn is not None:
            seen_doc_ids: set[str] = {
                str(d.get("metadata", {}).get("doc_id", ""))
                for d in docs
            }

            for hop in range(MAX_RETRIEVAL_HOPS):
                # Determine gap queries — structured path: read covered flags
                # directly (no LLM call); plain-text fallback: use marker check.
                if result is not None:
                    all_covered = all(si.covered for si in result.subissues)
                    if all_covered:
                        if trace is not None:
                            trace.append({
                                "icon": "✅",
                                "label": f"Gap check (hop {hop + 1})",
                                "detail": "all sub-issues covered — stopping",
                                "latency_ms": 0,
                            })
                        break
                    gap_queries = _gap_queries_from_result(result)
                else:
                    # Plain-text fallback: marker presence = there are gaps.
                    if _NO_BASIS_MARKER not in text:
                        break
                    # Use sub-issue texts as best-effort gap queries.
                    gap_queries = subs[:]

                if not gap_queries:
                    break

                if trace is not None:
                    trace.append({
                        "icon": "🔎",
                        "label": f"Gap check (hop {hop + 1})",
                        "detail": f"{len(gap_queries)} uncovered: "
                                  + " | ".join(q[:40] for q in gap_queries),
                        "latency_ms": 0,
                    })

                # Retrieve fresh docs for each gap query; skip already-seen docs.
                fresh: list[dict] = []
                for gq in gap_queries:
                    t_ret = time.perf_counter()
                    try:
                        new_docs = retrieve_fn(gq, MAX_FRESH_DOCS_PER_HOP)
                    except Exception as exc:
                        print(f"[reasoner] gap retrieval failed for {gq!r}: {exc}")
                        continue
                    added = 0
                    for doc in new_docs:
                        did = str(doc.metadata.get("doc_id", ""))
                        if did and did in seen_doc_ids:
                            continue
                        fresh.append(_doc_to_dict(doc))
                        if did:
                            seen_doc_ids.add(did)
                        added += 1
                    if trace is not None:
                        trace.append({
                            "icon": "📥",
                            "label": f"Gap retrieval hop {hop + 1}",
                            "detail": f"query: {gq[:50]!r} → {added} new doc(s)",
                            "latency_ms": round((time.perf_counter() - t_ret) * 1000, 1),
                        })

                if not fresh:
                    if trace is not None:
                        trace.append({
                            "icon": "⚠️",
                            "label": f"Reasoner hop {hop + 1}",
                            "detail": "gap queries returned no new docs — stopping",
                            "latency_ms": 0,
                        })
                    break

                docs = docs + fresh
                t_reason = time.perf_counter()
                text, result = _run_reasoning_pass(question, subs, docs)
                if trace is not None:
                    trace.append({
                        "icon": "🧠",
                        "label": f"Reasoner pass {hop + 1}",
                        "detail": (
                            f"{len(docs)} docs (+{len(fresh)} fresh), "
                            f"{len(subs)} sub-issues"
                        ),
                        "latency_ms": round((time.perf_counter() - t_reason) * 1000, 1),
                    })

        # ── Evidence-coverage summary for the answer gate ───────────────────
        # Structured path: deterministic from `covered` flags — unaffected by
        # the reasoner hallucinating fluent text instead of admitting a gap.
        # Plain-text fallback: string counting (fragile, kept for compatibility).
        if coverage is not None:
            n_subs = len(subs)
            if result is not None:
                n_uncovered = sum(1 for si in result.subissues if not si.covered)
            else:
                n_uncovered = (
                    min(text.count(_NO_BASIS_MARKER), n_subs) if text else n_subs
                )
            n_uncovered = min(n_uncovered, n_subs)
            coverage.update({
                "n_subissues":   n_subs,
                "n_uncovered":   n_uncovered,
                "n_covered":     n_subs - n_uncovered,
                "coverage_rate": (n_subs - n_uncovered) / n_subs if n_subs else 1.0,
            })

        return text or _single_shot(question, docs)

    except Exception as exc:
        print(f"[reasoner] failed, using single-shot generation: {exc}")
        return _single_shot(question, docs)
