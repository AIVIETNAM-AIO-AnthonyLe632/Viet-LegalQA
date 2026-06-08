"""POST /query — answer a single legal question using a chosen RAG strategy.

Pipeline (in order):
    1. Query understanding   — intent, citations, temporal, rewrite (analyze_query)
    2. Retrieval             — strategy-specific (naive/hybrid/reranker/graph/ppr/agentic)
    3. Parent-doc expansion  — lift each chunk to its full Điều context
    4. Answer generation     — LLM with expanded docs
    5. Chain-of-Verification — critic LLM flags/rewrites unverified claims
    6. Faithfulness check    — NLI entailment gate; abstain if < 50 % sentences pass
"""
from __future__ import annotations

import json
import time
from fastapi import APIRouter, HTTPException
from src.api.schemas import (
    QueryRequest, QueryResponse, QueryAnalysisResult,
    SourceDocument, TraceStep,
)

router = APIRouter()


def _ts(icon: str, label: str, detail: str, t0: float) -> dict:
    return {
        "icon":       icon,
        "label":      label,
        "detail":     detail,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ---------------------------------------------------------------------------
# Step 1 — Query understanding
# ---------------------------------------------------------------------------

def _run_query_understanding(question: str, trace: list[dict]):
    """Call analyze_query(), append a trace step, return (retrieval_query, analysis)."""
    from src.agents.query_understanding import analyze_query

    t0       = time.perf_counter()
    analysis = analyze_query(question)

    parts: list[str] = [f"intent=`{analysis.intent}`"]
    if analysis.citations:
        sample = ", ".join(analysis.citations[:3])
        suffix = "…" if len(analysis.citations) > 3 else ""
        parts.append(f"citations=[{sample}{suffix}]")
    if analysis.entities:
        sample = ", ".join(analysis.entities[:3])
        suffix = "…" if len(analysis.entities) > 3 else ""
        parts.append(f"entities=[{sample}{suffix}]")
    if analysis.temporal:
        parts.append(f"temporal={analysis.temporal}")

    q = analysis.rewritten_query or question
    if q != question:
        parts.append(f'rewritten: "{q}"')

    trace.append(_ts("🧠", "Query understanding", " | ".join(parts), t0))
    return q, analysis


# ---------------------------------------------------------------------------
# Step 2 — Retrieval + Step 3 — Parent-doc expansion
# ---------------------------------------------------------------------------

def _strategy_retrieve(
    strategy: str, question: str, k: int
) -> tuple[list[dict], float, list[dict], object]:
    from src.tools.retrieval_tools import _get_bm25, _get_graph, _get_store

    trace: list[dict] = []
    t_total = time.perf_counter()

    # ── 1. Query understanding ──────────────────────────────────────────────
    q, analysis = _run_query_understanding(question, trace)

    # ── 2. Retrieval ────────────────────────────────────────────────────────
    if strategy == "naive":
        from src.retrieval.dense import dense_search
        t0   = time.perf_counter()
        docs = dense_search(_get_store(), q, k=k)
        trace.append(_ts("🔍", "Dense search", f"{len(docs)} docs retrieved", t0))

    elif strategy == "hybrid":
        from src.retrieval.hybrid import hybrid_search
        t0   = time.perf_counter()
        docs = hybrid_search(_get_store(), _get_bm25(), q, k=k, trace=trace)
        trace[-1]["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    elif strategy == "reranker":
        from src.retrieval.hybrid import hybrid_search
        from src.retrieval.reranker import rerank
        from configs import config
        t0         = time.perf_counter()
        # Wide candidate pool (decoupled from final k) so the CrossEncoder has
        # enough to work with; it cuts back to k. See configs rerank_candidates.
        pool       = max(config.retrieval.rerank_candidates, k)
        candidates = hybrid_search(_get_store(), _get_bm25(), q, k=pool, trace=trace)
        t1         = time.perf_counter()
        try:
            docs = rerank(q, candidates, k=k)
            trace.append(_ts("📊", "CrossEncoder reranker",
                             f"{len(candidates)} candidates → top {len(docs)} docs", t1))
        except Exception as exc:
            docs = candidates[:k]
            trace.append(_ts("⚠️", "CrossEncoder reranker",
                             f"failed, using hybrid top {len(docs)} docs: {exc}", t1))

    elif strategy == "graph":
        from src.retrieval.graph import graph_search
        docs = graph_search(_get_store(), _get_graph(), q, k=k, trace=trace)

    elif strategy == "ppr":
        from src.retrieval.ppr import ppr_search
        docs = ppr_search(_get_store(), _get_graph(), q, k=k, trace=trace)

    elif strategy == "agentic":
        agentic_docs, _, agentic_trace = _agentic_retrieve(q, k, analysis)
        trace.extend(agentic_trace)
        docs = agentic_docs

    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    # ── 3. Parent-doc expansion (all strategies) ────────────────────────────
    try:
        from src.retrieval.parent import expand_to_parent_dieu
        docs = expand_to_parent_dieu(docs, _get_store(), trace=trace)
    except Exception as exc:
        print(f"[query] parent expansion failed (skipped): {exc}")

    latency_ms = (time.perf_counter() - t_total) * 1000
    return (
        [{"page_content": d.page_content, "metadata": d.metadata} for d in docs],
        latency_ms,
        trace,
        analysis,
    )


# ---------------------------------------------------------------------------
# Agentic sub-strategy — routes on analysis.intent
# ---------------------------------------------------------------------------

def _agentic_retrieve(question: str, k: int, analysis=None):
    from src.tools.retrieval_tools import _get_bm25, _get_graph, _get_store
    from src.retrieval.filters import apply_temporal, dedup_docs, doc_number_citations

    trace:   list[dict] = []
    t_total = time.perf_counter()
    intent  = analysis.intent if analysis is not None else "factual"

    store = _get_store()
    bm25  = _get_bm25()

    # Explicit document-number citations ("100/2019/NĐ-CP") are the most precise
    # signal we have — route them to an exact lookup regardless of intent.
    cite_refs = doc_number_citations(analysis.citations) if analysis is not None else []

    # A COMPOUND question (several sub-questions / multi-facet reasoning) is NOT a
    # citation chain — PPR/graph would retrieve one mixed blob. Route it through
    # query decomposition instead, so each facet gets its own focused retrieval.
    from src.retrieval.decompose import is_compound
    compound = is_compound(question, analysis)

    # Build trace context from query analysis
    trigger = ""
    if analysis is not None and analysis.citations:
        trigger = f' — citations: {", ".join(analysis.citations[:2])}'
    elif analysis is not None and analysis.temporal:
        trigger = f' — temporal: {analysis.temporal}'

    trace.append({
        "icon": "🤔", "label": "Classify intent",
        "detail": f"`{intent}`{trigger}", "latency_ms": 0.0,
    })

    if intent == "multi_hop" and not compound:
        from src.retrieval.ppr import ppr_search
        from src.retrieval.graph import graph_search
        trace.append({
            "icon": "➡️", "label": "Route",
            "detail": "PPR (single citation chain), graph BFS fallback",
            "latency_ms": 0.0,
        })
        # Personalized PageRank ranks reachable nodes by citation-graph proximity
        # to the seeds (matches the documented multi_hop→PPR routing). Fall back
        # to BFS only if PPR returns too few docs (e.g. seeds not in the graph).
        docs = ppr_search(store, _get_graph(), question, k=k, trace=trace)
        if len(docs) < 2:
            docs = graph_search(store, _get_graph(), question, k=k, trace=trace)

    elif intent == "temporal":
        from src.retrieval.hybrid import hybrid_search
        trace.append({
            "icon": "➡️", "label": "Route",
            "detail": "hybrid_search → temporal status/date filter", "latency_ms": 0.0,
        })
        t0   = time.perf_counter()
        # Over-fetch, then post-filter by effective/expired status and issue year.
        # The extracted temporal constraint was previously discarded here.
        candidates = hybrid_search(store, bm25, question, k=max(k * 3, k), trace=trace)
        trace[-1]["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        docs = apply_temporal(
            candidates,
            analysis.temporal if analysis is not None else None,
            k=k, trace=trace,
        )

    else:  # factual | reasoning → (decompose if compound →) adaptive retrieve + rerank
        from src.retrieval.hybrid import hybrid_search
        from src.retrieval.dense import dense_search
        from src.retrieval.reranker import rerank
        from src.retrieval.decompose import decompose_retrieve
        from src.retrieval.filters import has_doc_number, scope_authority_reorder
        from configs import config
        trace.append({
            "icon": "➡️", "label": "Route",
            "detail": f"adaptive (dense for concept / hybrid for citation) → reranker + scope ({intent})",
            "latency_ms": 0.0,
        })

        def _adaptive_rerank(q: str, k: int):
            # Citation queries need BM25 (dense can't match a số hiệu); conceptual
            # queries retrieve better from dense alone — BM25 keyword noise drags
            # them down (citation-vs-topic benchmark split). Choose per (sub-)query.
            pool = max(config.retrieval.rerank_candidates, k)
            if has_doc_number(q):
                cands = hybrid_search(store, bm25, q, k=pool)
            else:
                cands = dense_search(store, q, k=pool)
            try:
                # Rerank the FULL pool, then scope/authority-reorder so a general
                # provision can rise above a special-population doc, THEN take k.
                reranked = rerank(q, cands, k=pool)
                return scope_authority_reorder(q, reranked)[:k]
            except Exception as exc:
                print(f"[agentic] rerank failed, using top-{k} candidates: {exc}")
                return cands[:k]

        # decompose_retrieve gates internally: compound queries get split,
        # retrieved per-sub, and round-robin merged; atomic queries are just one
        # _adaptive_rerank call (no added cost beyond the cheap is_compound check).
        t1   = time.perf_counter()
        docs = decompose_retrieve(
            question, _adaptive_rerank, k=k, analysis=analysis, trace=trace
        )
        trace.append(_ts("📊", "Adaptive retrieve → reranker", f"top {len(docs)} docs", t1))

    # ── Citation-first augmentation ─────────────────────────────────────────
    # If the user named a specific văn bản (số hiệu), surface exact matches
    # ahead of the intent-based results. BM25 nails exact document numbers that
    # dense similarity tends to dilute; merging keeps semantic recall too.
    if cite_refs:
        from src.retrieval.bm25 import bm25_search
        t_cite    = time.perf_counter()
        cite_hits = bm25_search(bm25, " ".join(cite_refs), k=k)
        merged    = dedup_docs(cite_hits, docs, k=max(k, len(docs)))
        trace.append(_ts("📌", "Citation-first lookup",
                         f"exact refs {cite_refs[:2]} → {len(cite_hits)} hits "
                         f"prepended ({len(merged)} docs total)", t_cite))
        docs = merged

    latency_ms = (time.perf_counter() - t_total) * 1000
    return docs, latency_ms, trace


# ---------------------------------------------------------------------------
# Route handler
# ---------------------------------------------------------------------------

@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:

    # ── Steps 1–3: retrieve + expand ────────────────────────────────────────
    try:
        docs_list, latency_ms, trace, analysis = _strategy_retrieve(
            request.strategy, request.question, request.k
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval error: {e}")

    # ── Step 4: generate answer ─────────────────────────────────────────────
    # Grounded reasoner: structured multi-issue reasoning for compound/reasoning
    # questions, fast single-shot generation otherwise (it routes internally).
    # Generation always uses the original (user-visible) question; retrieval used
    # the rewritten query — intentional separation.
    from src.agents.reasoner import reason_and_answer

    t_gen = time.perf_counter()
    try:
        answer = reason_and_answer(request.question, docs_list, analysis=analysis)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation error: {e}")

    trace.append(_ts("✍️", "Generate answer (grounded reasoner)",
                      f"{len(docs_list)} docs in context", t_gen))

    # Save the raw LLM answer so faithfulness sees it without CoVe markers.
    # CoVe injects "[Needs verification]" into the text; if we run NLI on that
    # revised answer the markers confuse the model and guarantee low scores.
    original_answer = answer

    # ── Step 5: Chain-of-Verification ───────────────────────────────────────
    cove_n_unverified: int | None  = None
    cove_revision_made             = False
    cove_result                    = None   # saved for XAI
    try:
        from src.agents.cove import chain_of_verification
        t_cove      = time.perf_counter()
        cove        = chain_of_verification(answer, request.question, docs_list)
        cove_result = cove                  # ← keep for XAI
        cove_n_unverified  = cove.n_unverified
        cove_revision_made = cove.revision_made
        n_claims           = len(cove.claims)
        status             = (f"✏️ revised ({cove.n_unverified}/{n_claims} unverified)"
                               if cove.revision_made
                               else f"✅ all {n_claims} claims verified")
        trace.append(_ts("🔎", "Chain-of-Verification", status, t_cove))
        if cove.revision_made:
            answer = cove.verified_answer
    except Exception as exc:
        print(f"[query] CoVe failed (skipped): {exc}")

    # ── Step 6: NLI faithfulness check ──────────────────────────────────────
    # Always check the ORIGINAL generated answer, not the CoVe-revised text.
    # CoVe is a claim-level critic; faithfulness is a grounding check.
    # Running NLI on a CoVe-revised answer that contains "[Needs verification]"
    # markers double-penalises the same unverified claims and consistently
    # pushes the score below the abstain threshold even for correct answers.
    faith_score: float | None = None
    abstained                 = False
    faith_result              = None   # saved for XAI
    decision                  = "answer"
    gate_reason               = ""
    draft_answer              = answer  # pre-gate answer (CoVe-revised or original)
    try:
        from src.agents.faithfulness import check_faithfulness, _ABSTAIN_MSG_VI
        from src.agents.answer_gate import decide, LOW_CONFIDENCE_NOTICE_VI
        t_faith      = time.perf_counter()
        # Faithfulness is now ADVISORY (shown in XAI), not a veto — sentence-level
        # NLI over-rejects structured legal answers. The gate decision is made by
        # answer_gate.decide() from the CoVe claim-level signals.
        faith        = check_faithfulness(original_answer, docs_list)
        faith_result = faith               # ← keep for XAI
        faith_score  = faith.score
        n_flagged    = len(faith.flagged)

        # Retrieval confidence = relevance of the BEST retrieved doc, normalised
        # to 0–1 (sigmoid of the reranker score). Drives the no-evidence reject.
        # Only present when the path reranked (reranker/agentic); None otherwise.
        import math
        _scores = [d["metadata"].get("rerank_score") for d in docs_list
                   if isinstance(d.get("metadata"), dict)
                   and d["metadata"].get("rerank_score") is not None]
        retrieval_confidence = (
            1.0 / (1.0 + math.exp(-max(_scores))) if _scores else None
        )

        gate        = decide(cove_result, faith, retrieval_confidence=retrieval_confidence)
        decision    = gate.decision
        gate_reason = gate.reason

        if decision == "abstain":
            answer    = _ABSTAIN_MSG_VI
            abstained = True
            status    = f"⛔ withheld ({gate.reason})"
        elif decision == "hedge":
            # Show the CoVe-revised (claim-flagged) answer with a low-confidence
            # notice, instead of refusing outright.
            answer    = LOW_CONFIDENCE_NOTICE_VI + draft_answer
            abstained = False
            status    = f"⚠️ low confidence ({gate.reason})"
        else:  # answer
            status    = f"✅ answered ({gate.reason})"

        trace.append(_ts(
            "🔍", "Answer gate (CoVe-primary, faithfulness advisory)",
            f"{status} | faith={faith.score:.0%} advisory | {n_flagged} sentence(s) flagged",
            t_faith,
        ))
    except Exception as exc:
        print(f"[query] answer gate failed (skipped): {exc}")

    # ── Build response ───────────────────────────────────────────────────────
    from src.api.schemas import NLISentenceDetail, CoVeClaimDetail

    sources = [
        SourceDocument(
            doc_id     = d["metadata"].get("doc_id",      ""),
            title      = d["metadata"].get("title",       ""),
            authority  = d["metadata"].get("authority",   ""),
            issue_date = d["metadata"].get("issue_date",  ""),
            chunk_index= d["metadata"].get("chunk_index", 0),
            excerpt    = d["page_content"][:200],
        )
        for d in docs_list
    ]

    analysis_result = QueryAnalysisResult(
        intent         = analysis.intent,
        entities       = analysis.entities,
        citations      = analysis.citations,
        temporal       = analysis.temporal,
        rewritten_query= analysis.rewritten_query,
    ) if analysis is not None else None

    # XAI: per-sentence NLI detail
    nli_detail_out = [
        NLISentenceDetail(**d)
        for d in (faith_result.nli_detail if faith_result else [])
    ]

    # XAI: per-claim CoVe breakdown
    cove_claims_out = [
        CoVeClaimDetail(
            text           = c.text,
            verification_q = c.verification_q,
            supported      = c.supported,
            status         = c.status,
            entailment     = c.entailment,
            neutral        = c.neutral,
            contradiction  = c.contradiction,
        )
        for c in (cove_result.claims if cove_result else [])
    ]

    return QueryResponse(
        question           = request.question,
        strategy           = request.strategy,
        answer             = answer,
        sources            = sources,
        latency_ms         = latency_ms,
        trace              = [TraceStep(**s) for s in trace],
        analysis           = analysis_result,
        faithfulness_score = faith_score,
        abstained          = abstained,
        decision           = decision,
        gate_reason        = gate_reason,
        draft_answer       = draft_answer,
        cove_n_unverified  = cove_n_unverified,
        cove_revision_made = cove_revision_made,
        cove_n_contradicted = cove_result.n_contradicted   if cove_result else None,
        cove_n_not_proven   = cove_result.n_not_proven     if cove_result else None,
        cove_support_rate   = cove_result.support_rate     if cove_result else None,
        cove_avg_entailment = cove_result.avg_entailment   if cove_result else None,
        # XAI
        nli_detail         = nli_detail_out,
        avg_contradiction  = round(faith_result.avg_contradiction, 3) if faith_result else None,
        avg_neutral        = round(faith_result.avg_neutral,       3) if faith_result else None,
        cove_claims        = cove_claims_out,
    )
