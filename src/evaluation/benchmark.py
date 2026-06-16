"""Run all 6 RAG strategies against the gold set and produce a results table.

Strategies evaluated
--------------------
  naive     — dense-only vector search
  hybrid    — BM25 + dense fused with RRF
  reranker  — hybrid candidates re-scored by CrossEncoder
  graph     — BFS over citation graph (2-hop)
  ppr       — Personalized PageRank over citation graph  ← RQ4 comparison
  agentic   — intent-classified routing

Metrics computed per strategy
------------------------------
  recall@k          — fraction of gold docs found in top-k
  ndcg@k            — rank-discounted relevance (nDCG)
  mrr@k             — reciprocal rank of first hit (MRR)
  precision@k       — precision in top-k
  map               — mean average precision (full ranking)
  avg_latency_ms    — wall-clock retrieval + generation time

Optional metrics (require LLM answer generation)
-------------------------------------------------
  ragas_*              — RAGAS: faithfulness, response_relevancy, context_precision
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from langchain_core.documents import Document

from configs import config
from src.evaluation.gold_set import load_gold_set
from src.evaluation.metrics import (
    aggregate_metrics,
    average_precision,
    compute_ragas_metrics,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def aggregate_metrics_ragas(
    questions: list[str],
    answers: list[str],
    contexts: list[list[str]],
    ground_truths: list[str],
) -> dict[str, float]:
    """Run RAGAS and prefix keys to distinguish from retrieval metrics."""
    raw = compute_ragas_metrics(questions, answers, contexts, ground_truths)
    if "ragas_error" in raw:
        print(f"  RAGAS error: {raw['ragas_error']}")
        return {}
    return {f"ragas_{k}": v for k, v in raw.items() if isinstance(v, float)}


# ---------------------------------------------------------------------------
# Per-strategy retrieval functions
# ---------------------------------------------------------------------------

def _retrieve_naive(query: str, k: int = 5) -> list[Document]:
    from src.retrieval.dense import dense_search
    from src.tools.retrieval_tools import _get_store
    return dense_search(_get_store(), query, k=k)


def _retrieve_hybrid(query: str, k: int = 5) -> list[Document]:
    from src.retrieval.hybrid import hybrid_search
    from src.tools.retrieval_tools import _get_bm25, _get_store
    return hybrid_search(_get_store(), _get_bm25(), query, k=k)


def _retrieve_reranker(query: str, k: int = 5) -> list[Document]:
    from src.retrieval.hybrid import hybrid_search
    from src.retrieval.reranker import rerank
    from src.tools.retrieval_tools import _get_bm25, _get_store
    # Wide candidate pool (decoupled from final k) → reranker cuts to k.
    pool = max(config.retrieval.rerank_candidates, k)
    candidates = hybrid_search(_get_store(), _get_bm25(), query, k=pool)
    return rerank(query, candidates, k=k)


def _retrieve_graph(query: str, k: int = 5) -> list[Document]:
    from src.retrieval.graph import graph_search
    from src.tools.retrieval_tools import _get_graph, _get_store
    return graph_search(_get_store(), _get_graph(), query, k=k)


def _retrieve_ppr(query: str, k: int = 5) -> list[Document]:
    """Personalized PageRank retrieval — RQ4 comparison strategy."""
    from src.retrieval.ppr import ppr_search
    from src.tools.retrieval_tools import _get_graph, _get_store
    return ppr_search(_get_store(), _get_graph(), query, k=k)


def _retrieve_agentic(query: str, k: int = 5) -> list[Document]:
    """Production-faithful agentic retrieval.

    Previously this used raw keyword matching for intent routing and omitted
    citation-first augmentation, so benchmark numbers did not reflect the served
    system. This version mirrors query.py::_agentic_retrieve exactly:
      - Intent comes from analyze_query() (LLM + rule fallback), not keywords.
      - Citation-first BM25 augmentation is included.
      - analysis is passed to is_compound() and decompose_retrieve() so compound
        detection uses entity counts from query understanding.
      - analysis.temporal is forwarded to apply_temporal().

    SYNC NOTE: keep the routing logic here aligned with _agentic_retrieve() in
    src/api/routers/query.py. The benchmark intentionally omits the trace list
    (no API response needed) but is otherwise identical.
    """
    from src.agents.query_understanding import analyze_query
    from src.retrieval.dense import dense_search
    from src.retrieval.decompose import decompose_retrieve, is_compound
    from src.retrieval.filters import (
        apply_temporal, dedup_docs, doc_number_citations,
        has_doc_number, scope_authority_reorder,
    )
    from src.retrieval.hybrid import hybrid_search
    from src.retrieval.reranker import rerank
    from src.tools.retrieval_tools import _get_bm25, _get_graph, _get_store

    store    = _get_store()
    bm25     = _get_bm25()
    analysis = analyze_query(query)
    intent   = analysis.intent
    compound = is_compound(query, analysis)

    # Explicit document-number citations warrant an exact BM25 lookup regardless
    # of intent — dense similarity dilutes exact citation numbers.
    cite_refs = doc_number_citations(analysis.citations)

    if intent == "multi_hop" and not compound:
        from src.retrieval.graph import graph_search
        from src.retrieval.ppr import ppr_search
        docs = ppr_search(store, _get_graph(), query, k=k, initial_k=3)
        if len(docs) < 2:
            docs = graph_search(store, _get_graph(), query, k=k, initial_k=3, max_hops=2)

    elif intent == "temporal":
        candidates = hybrid_search(store, bm25, query, k=max(k * 3, k))
        docs = apply_temporal(candidates, analysis.temporal, k=k)

    else:  # factual | reasoning → adaptive retrieve + rerank (+ decompose if compound)
        def _adaptive_rerank(q: str, k: int) -> list[Document]:
            pool  = max(config.retrieval.rerank_candidates, k)
            cands = hybrid_search(store, bm25, q, k=pool) if has_doc_number(q) \
                    else dense_search(store, q, k=pool)
            try:
                ranked = rerank(q, cands, k=pool)
                return scope_authority_reorder(q, ranked)[:k]
            except Exception as exc:
                print(f"[benchmark agentic] rerank failed, using candidates: {exc}")
                return cands[:k]

        docs = decompose_retrieve(query, _adaptive_rerank, k=k, analysis=analysis)

    # Citation-first augmentation: prepend exact BM25 hits for named văn bản so
    # they surface ahead of intent-routed semantic results.
    if cite_refs:
        from src.retrieval.bm25 import bm25_search
        cite_hits = bm25_search(bm25, " ".join(cite_refs), k=k)
        docs = dedup_docs(cite_hits, docs, k=max(k, len(docs)))

    # Safety fallback (matches production router).
    if len(docs) < 2:
        docs = dense_search(store, query, k=k)
    return docs


# Strategy registry — ALL six strategies including ppr
STRATEGIES: dict[str, Callable] = {
    "naive":    _retrieve_naive,
    "hybrid":   _retrieve_hybrid,
    "reranker": _retrieve_reranker,
    "graph":    _retrieve_graph,
    "ppr":      _retrieve_ppr,
    "agentic":  _retrieve_agentic,
}


# ---------------------------------------------------------------------------
# Answer generation (needed for RAGAS and faithfulness)
# ---------------------------------------------------------------------------

def _generate_answer(question: str, docs: list[Document]) -> str:
    """Generate an answer from retrieved docs using the configured LLM."""
    import json
    from src.tools.retrieval_tools import generate_answer_tool
    docs_json = json.dumps(
        [{"page_content": d.page_content, "metadata": d.metadata} for d in docs],
        ensure_ascii=False,
    )
    return generate_answer_tool.invoke({"query": question, "docs_json": docs_json})


# ---------------------------------------------------------------------------
# Main benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(
    strategies: list[str] | None = None,
    gold_path: str | None = None,
    recall_k: int | None = None,
    ndcg_k: int | None = None,
    output_dir: str | None = None,
    sample_n: int | None = None,
    use_ragas: bool = False,
    per_type_breakdown: bool = False,
    judge_correctness: bool = False,
    labeled_only: bool = True,
    subset: str | None = None,
) -> dict[str, dict]:
    """
    Run each strategy against the gold set and return per-strategy metric summaries.

    Parameters
    ----------
    strategies       : list of strategy names to run (default: all 6)
    recall_k         : k for Recall@k
    ndcg_k           : k for nDCG@k and MRR@k
    sample_n         : limit gold queries (None = all)
    use_ragas        : generate answers and run RAGAS faithfulness/relevancy
    per_type_breakdown: compute separate metric averages per query_type
    labeled_only     : keep only entries with a non-empty expected_doc_ids.
                       IR metrics (recall/ndcg/mrr/precision/map) are 0.0 by
                       definition when no relevant IDs exist, so including
                       unlabeled rows drags every average toward zero and makes
                       strategy comparison meaningless. Defaults to True so every
                       caller (CLI, API, UI, eval tools) reports real numbers;
                       pass False only if you deliberately want the raw set.
    subset           : keep only entries whose "subset" field matches (e.g.
                       "citation", "multi_hop", "topic"). None = all subsets.

    Returns
    -------
    dict  strategy → {metric: value, ..., "_per_type": {query_type: {metric: value}}}
    The "_per_type" key is stripped by the API router before serialisation.
    """
    _gold_path  = gold_path  or config.evaluation.gold_set_path
    _recall_k   = recall_k   or config.evaluation.recall_k
    _ndcg_k     = ndcg_k     or config.evaluation.ndcg_k
    _output_dir = output_dir or config.paths.results

    entries = load_gold_set(_gold_path)

    # ── Filter BEFORE sampling ───────────────────────────────────────────────
    # The gold set lists unlabeled "needs_review" rows first; a naive
    # entries[:sample_n] would sample exactly those and report all-zero metrics.
    if subset:
        entries = [e for e in entries if e.get("subset") == subset]
    if labeled_only:
        # A row counts as scorable only if it has expected_doc_ids AND is not
        # still flagged needs_review. Rows whose expected_doc_ids were filled
        # with the *entire* candidate list (a placeholder, not a curated gold
        # label) keep label_status=="needs_review" — including them would
        # inflate Recall/precision by crediting tangential candidates as relevant.
        entries = [
            e for e in entries
            if e.get("expected_doc_ids") and e.get("label_status") != "needs_review"
        ]
    if sample_n:
        entries = entries[:sample_n]

    n_labeled = sum(1 for e in entries if e.get("expected_doc_ids"))
    print(f"[benchmark] {len(entries)} queries selected "
          f"({n_labeled} labeled, {len(entries) - n_labeled} unlabeled)", flush=True)
    if not entries:
        raise ValueError(
            "No gold-set entries selected. Check --subset, --sample, and "
            "--labeled-only/--no-labeled-only."
        )

    selected = strategies or list(STRATEGIES.keys())
    # Need LLM answers if any generation-dependent option is on
    need_answers = use_ragas or judge_correctness

    all_results: dict[str, dict] = {}
    csv_rows:    list[dict]      = []

    for strategy_name in selected:
        if strategy_name not in STRATEGIES:
            print(f"[benchmark] Unknown strategy '{strategy_name}' — skipping.")
            continue

        retrieve_fn = STRATEGIES[strategy_name]
        print(f"\n[benchmark] ▶ {strategy_name}  ({len(entries)} queries)")

        per_query:    list[dict[str, float]] = []
        latencies:    list[float]            = []
        correctness:  list[float]            = []   # LLM-judge answer-correctness
        per_type:     dict[str, list[dict]]  = {}   # query_type → [per-query metrics]

        ragas_questions:    list[str]        = []
        ragas_answers:      list[str]        = []
        ragas_contexts:     list[list[str]]  = []
        ragas_ground_truths:list[str]        = []

        for entry in entries:
            question     = entry["question"]
            relevant_ids = entry.get("expected_doc_ids", [])
            query_type   = entry.get("query_type", "unknown")

            # ── Retrieval (always timed) ──────────────────────────────────────
            t0   = time.perf_counter()
            docs = retrieve_fn(question, k=max(_recall_k, _ndcg_k))

            answer: str | None = None
            if need_answers:
                try:
                    answer = _generate_answer(question, docs)
                except Exception as exc:
                    print(f"  [benchmark] answer generation failed: {exc}")
                    answer = ""

            latency_ms = (time.perf_counter() - t0) * 1000

            # ── IR metrics ───────────────────────────────────────────────────
            retrieved_ids = [d.metadata.get("doc_id", "") for d in docs]
            q_metrics = {
                f"recall@{_recall_k}":    recall_at_k(retrieved_ids, relevant_ids, _recall_k),
                f"ndcg@{_ndcg_k}":        ndcg_at_k(retrieved_ids, relevant_ids, _ndcg_k),
                f"mrr@{_ndcg_k}":         mrr_at_k(retrieved_ids, relevant_ids, _ndcg_k),
                f"precision@{_recall_k}": precision_at_k(retrieved_ids, relevant_ids, _recall_k),
                "map":                    average_precision(retrieved_ids, relevant_ids),
            }
            per_query.append(q_metrics)
            latencies.append(latency_ms)

            # ── Per-type tracking ─────────────────────────────────────────────
            if per_type_breakdown:
                per_type.setdefault(query_type, []).append(q_metrics)

            # ── LLM-judge answer correctness (needs a reference answer) ──────
            if judge_correctness and answer:
                reference = entry.get("answer_ground_truth", "")
                if reference:
                    try:
                        from src.evaluation.llm_judge import judge_correctness as _judge
                        res = _judge(question, answer, reference)
                        if res.score is not None:
                            correctness.append(res.score)
                    except Exception as exc:
                        print(f"  [benchmark] correctness judging failed: {exc}")

            # ── RAGAS data collection ─────────────────────────────────────────
            if use_ragas:
                ragas_questions.append(question)
                ragas_answers.append(answer or "")
                ragas_contexts.append([d.page_content for d in docs])
                ragas_ground_truths.append(entry.get("answer_ground_truth", ""))

        # ── Aggregate metrics ─────────────────────────────────────────────────
        summary = aggregate_metrics(per_query)
        summary["avg_latency_ms"] = (
            sum(latencies) / len(latencies) if latencies else 0.0
        )

        if correctness:
            # Averaged over the (currently few) rows that have a reference answer.
            summary["avg_answer_correctness"] = round(
                sum(correctness) / len(correctness), 4
            )
            summary["n_correctness_judged"] = len(correctness)

        if use_ragas and ragas_questions:
            print(f"  Running RAGAS ({len(ragas_questions)} queries)…")
            ragas_scores = aggregate_metrics_ragas(
                ragas_questions, ragas_answers,
                ragas_contexts, ragas_ground_truths,
            )
            summary.update(ragas_scores)

        # ── Per-type aggregation ──────────────────────────────────────────────
        per_type_summary: dict[str, dict] = {}
        if per_type_breakdown:
            for qtype, qtype_metrics in per_type.items():
                per_type_summary[qtype] = aggregate_metrics(qtype_metrics)

        all_results[strategy_name] = {
            **summary,
            "_per_type": per_type_summary,   # stripped by router before JSON serialisation
        }
        csv_rows.append({"strategy": strategy_name, **summary})

        # Progress log
        r_k = summary.get(f"recall@{_recall_k}", 0)
        n_k = summary.get(f"ndcg@{_ndcg_k}", 0)
        m_k = summary.get(f"mrr@{_ndcg_k}", 0)
        lat = summary.get("avg_latency_ms", 0)
        print(f"  recall@{_recall_k}={r_k:.3f}  ndcg@{_ndcg_k}={n_k:.3f}  "
              f"mrr@{_ndcg_k}={m_k:.3f}  latency={lat:.0f}ms")

    # ── Write CSV ─────────────────────────────────────────────────────────────
    Path(_output_dir).mkdir(parents=True, exist_ok=True)
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = Path(_output_dir) / f"benchmark_{ts}.csv"
    if csv_rows:
        fieldnames = ["strategy"] + [k for k in csv_rows[0] if k != "strategy"]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    print(f"\nResults saved → {csv_path}")

    run_benchmark.last_csv_path = str(csv_path)
    run_benchmark.last_selection = {
        "n_queries": len(entries),
        "n_labeled": n_labeled,
        "labeled_only": labeled_only,
        "subset": subset or "all",
    }

    _print_table(
        {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
         for k, v in all_results.items()}
    )
    return all_results


# ---------------------------------------------------------------------------
# Intent-classification accuracy (the hidden single point of failure)
# ---------------------------------------------------------------------------
# Query understanding routes EVERYTHING; a wrong intent sends the query down the
# wrong retrieval path. Yet intent was previously unmeasured. This scores
# analyze_query().intent against the gold `query_type` label and prints a
# confusion matrix, so the most upstream module finally has a number.
#
# Independent of retrieval: needs only the LLM (use_llm=True) — no Chroma/graph —
# or runs fully offline against the rule-based fallback (use_llm=False).

def evaluate_intent_accuracy(
    gold_path: str | None = None,
    use_llm: bool = True,
    sample_n: int | None = None,
) -> dict:
    """Score intent classification against gold `query_type`.

    Returns {accuracy, n, per_class:{label:{precision,recall,support}},
             confusion:{gold:{pred:count}}, mode}. Entries without a recognised
    gold query_type are skipped.
    """
    from collections import defaultdict
    from src.agents.query_understanding import analyze_query

    _LABELS = ("factual", "multi_hop", "temporal", "reasoning")
    entries = load_gold_set(gold_path or config.evaluation.gold_set_path)
    entries = [e for e in entries if e.get("query_type") in _LABELS]
    if sample_n:
        entries = entries[:sample_n]
    if not entries:
        raise ValueError("No gold entries with a recognised query_type to score.")

    mode = "LLM" if use_llm else "rule-based"
    print(f"\n[intent] scoring {len(entries)} queries ({mode} classifier)…", flush=True)

    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    n_correct = 0
    for e in entries:
        gold = e["query_type"]
        try:
            pred = analyze_query(e["question"], use_llm=use_llm).intent
        except Exception as exc:
            print(f"  [intent] analyze failed ({exc}); counting as 'error'")
            pred = "error"
        confusion[gold][pred] += 1
        n_correct += int(pred == gold)

    n = len(entries)
    accuracy = round(n_correct / n, 4) if n else 0.0

    # Per-class precision / recall from the confusion matrix.
    per_class: dict[str, dict] = {}
    for label in _LABELS:
        support = sum(confusion[label].values()) if label in confusion else 0  # gold count
        tp      = confusion.get(label, {}).get(label, 0)
        pred_ct = sum(confusion[g].get(label, 0) for g in confusion)
        precision = round(tp / pred_ct, 4) if pred_ct else 0.0
        recall    = round(tp / support, 4) if support else 0.0
        if support or pred_ct:
            per_class[label] = {"precision": precision, "recall": recall, "support": support}

    result = {
        "accuracy":  accuracy,
        "n":         n,
        "mode":      mode,
        "per_class": per_class,
        "confusion": {g: dict(p) for g, p in confusion.items()},
    }
    _print_intent_report(result)
    return result


def _print_intent_report(r: dict) -> None:
    preds = sorted({p for row in r["confusion"].values() for p in row})
    name_w = max([len("gold\\pred")] + [len(g) for g in r["confusion"]] + [8])
    print("\n" + "=" * 60)
    print(f"INTENT CLASSIFICATION — accuracy {r['accuracy']:.1%} "
          f"({r['n']} queries, {r['mode']})")
    print("=" * 60)
    header = f"{'gold\\pred':<{name_w}}" + "".join(f"{p:>12}" for p in preds)
    print(header)
    for gold in sorted(r["confusion"]):
        row = f"{gold:<{name_w}}" + "".join(
            f"{r['confusion'][gold].get(p, 0):>12}" for p in preds
        )
        print(row)
    print("-" * 60)
    for label, m in r["per_class"].items():
        print(f"  {label:<10} P={m['precision']:.2f}  R={m['recall']:.2f}  "
              f"(support {m['support']})")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Console table printer
# ---------------------------------------------------------------------------

def _print_table(results: dict[str, dict]) -> None:
    if not results:
        return
    strategies = list(results.keys())
    metrics    = list(next(iter(results.values())).keys())
    col_w      = 18
    header = f"{'Strategy':<15}" + "".join(f"{m:>{col_w}}" for m in metrics)
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for strategy, scores in results.items():
        row = f"{strategy:<15}" + "".join(f"{scores.get(m, 0):>{col_w}.4f}" for m in metrics)
        print(row)
    print("=" * len(header) + "\n")
