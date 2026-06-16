"""Component ablation for the `agentic` retrieval strategy.

Answers the reviewer's central question — *which component actually produces the
`agentic` gain?* — by re-running the benchmark with one component disabled at a
time and reporting the delta in IR metrics (Recall/nDCG/MRR/MAP).

How this works
--------------
`abl_full` reproduces `benchmark.STRATEGIES["agentic"]` exactly: it uses the
same LLM-based intent classifier (via analyze_query()), the same citation-first
BM25 augmentation, and the same rerank/scope/decompose path. The other variants
are parametrized copies with one component removed. Every variant runs through
the same `run_benchmark` machinery (gold-set filtering, metrics, CSV writer) so
all deltas are directly comparable to the reported agentic numbers in Table 1.

Variant matrix
--------------
  abl_full          full agentic (= benchmark.STRATEGIES["agentic"] baseline)
  abl_no_rerank     drop the CrossEncoder rerank in the adaptive path
  abl_no_scope      drop scope/authority reorder
  abl_no_routing    force every query down the adaptive (factual) path,
                    bypassing intent-based PPR/temporal routing
  abl_no_decomp     never decompose compound queries (single retrieval call)
  abl_no_citation   drop the citation-first BM25 augmentation
  naive, reranker   reference anchors (already in benchmark.STRATEGIES)

Each "no_X" delta vs `abl_full` is the marginal contribution of component X:
a large negative delta means removing X hurt → X carries weight.
A delta near zero means X is not contributing on this gold set.

Usage
-----
    python scripts/ablation.py                  # all variants, full gold set
    python scripts/ablation.py --per-type       # + per query_type breakdown
    python scripts/ablation.py --subset citation
    python scripts/ablation.py --variants abl_full,abl_no_rerank --sample 20

Writes a timestamped CSV to results/ (via run_benchmark) and prints a delta
table. Retrieval-only by default; pass --judge-correctness / --ragas to also
measure the *answer-quality* half of the ablation (needs LLM generation).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Parametrized agentic variant factory
# ---------------------------------------------------------------------------

def make_agentic_variant(
    *,
    use_rerank: bool = True,
    use_scope: bool = True,
    use_routing: bool = True,
    use_decomp: bool = True,
    use_citation: bool = True,
):
    """Build an `agentic`-style retrieval fn with selected components on/off.

    Defaults reproduce benchmark._retrieve_agentic exactly — LLM intent routing,
    citation-first augmentation, rerank, scope reorder, decomposition all on.
    Each variant turns one flag off so the delta vs abl_full isolates that
    component's contribution.
    """

    def _retrieve(query: str, k: int = 5) -> list[Document]:
        from configs import config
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
        cite_refs = doc_number_citations(analysis.citations) if use_citation else []

        # ── Routing (ablatable) ──────────────────────────────────────────────
        routed = False
        if use_routing and intent == "multi_hop" and not compound:
            from src.retrieval.graph import graph_search
            from src.retrieval.ppr import ppr_search
            docs = ppr_search(store, _get_graph(), query, k=k, initial_k=3)
            if len(docs) < 2:
                docs = graph_search(store, _get_graph(), query, k=k, initial_k=3, max_hops=2)
            routed = True
        elif use_routing and intent == "temporal":
            candidates = hybrid_search(store, bm25, query, k=max(k * 3, k))
            docs = apply_temporal(candidates, analysis.temporal, k=k)
            routed = True

        # ── Adaptive factual/reasoning path (default + no_routing fallthrough) ─
        if not routed:
            def _adaptive_rerank(q: str, k: int):
                pool  = max(config.retrieval.rerank_candidates, k)
                cands = hybrid_search(store, bm25, q, k=pool) if has_doc_number(q) \
                        else dense_search(store, q, k=pool)
                if use_rerank:
                    try:
                        ranked = rerank(q, cands, k=pool)
                    except Exception as exc:
                        print(f"[ablation] rerank failed, raw candidates: {exc}")
                        ranked = cands
                else:
                    ranked = cands
                if use_scope:
                    ranked = scope_authority_reorder(q, ranked)
                return ranked[:k]

            if use_decomp:
                docs = decompose_retrieve(query, _adaptive_rerank, k=k, analysis=analysis)
            else:
                docs = _adaptive_rerank(query, k)

        # ── Citation-first augmentation (ablatable) ──────────────────────────
        if cite_refs:
            from src.retrieval.bm25 import bm25_search
            cite_hits = bm25_search(bm25, " ".join(cite_refs), k=k)
            docs = dedup_docs(cite_hits, docs, k=max(k, len(docs)))

        if len(docs) < 2:
            docs = dense_search(store, query, k=k)
        return docs

    return _retrieve


# variant name → component toggles (one component flipped off vs abl_full)
VARIANTS: dict[str, dict] = {
    "abl_full":         dict(),                        # production agentic baseline
    "abl_no_rerank":    dict(use_rerank=False),
    "abl_no_scope":     dict(use_scope=False),
    "abl_no_routing":   dict(use_routing=False),
    "abl_no_decomp":    dict(use_decomp=False),
    "abl_no_citation":  dict(use_citation=False),
}

# Reference anchors already defined in benchmark.STRATEGIES.
ANCHORS = ["naive", "reranker"]


# ---------------------------------------------------------------------------
# Delta table
# ---------------------------------------------------------------------------

def _print_deltas(results: dict[str, dict], baseline: str = "abl_full") -> None:
    """Print each variant's metric delta vs the baseline (component contribution)."""
    if baseline not in results:
        print(f"[ablation] baseline {baseline!r} not in results; skipping delta table.")
        return
    base = results[baseline]
    metrics = [m for m in base if not m.startswith("_")
               and any(m.startswith(p) for p in ("recall@", "ndcg@", "mrr@", "precision@", "map"))]
    metrics = sorted(metrics)

    name_w = max(len(n) for n in results) + 2
    header = f"{'variant':<{name_w}}" + "".join(f"{m:>14}" for m in metrics)
    print("\n" + "=" * len(header))
    print(f"Δ vs {baseline}  (negative delta = removing that component HURTS → it carries weight)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, scores in results.items():
        if name == baseline:
            row = f"{name:<{name_w}}" + "".join(f"{scores.get(m, 0):>14.4f}" for m in metrics)
        else:
            row = f"{name:<{name_w}}" + "".join(
                f"{scores.get(m, 0) - base.get(m, 0):>+14.4f}" for m in metrics
            )
        print(row)
    print("=" * len(header) + "\n")
    print("Read: `abl_no_X` row = metric WITHOUT component X. A large negative delta "
          "means removing X hurt → X carries weight. A delta near 0 means X is not "
          "contributing on this gold set. `abl_plus_citation` shows what the router's "
          "citation-first lookup would ADD to the benchmarked agentic.\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate agentic retrieval components")
    parser.add_argument("--variants", default="all",
                        help=f"comma-separated subset of {list(VARIANTS)} or 'all'")
    parser.add_argument("--no-anchors", action="store_true",
                        help="omit the naive/reranker reference rows")
    parser.add_argument("--sample", type=int, default=0, help="limit gold queries (0 = all)")
    parser.add_argument("--recall-k", type=int, default=5)
    parser.add_argument("--ndcg-k", type=int, default=10)
    parser.add_argument("--per-type", action="store_true",
                        help="break metrics down by gold query_type")
    parser.add_argument("--subset", choices=["topic", "citation", "multi_hop"], default=None)
    parser.add_argument("--labeled-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ragas", action="store_true",
                        help="also generate answers + RAGAS (answer-quality ablation)")
    parser.add_argument("--judge-correctness", action="store_true",
                        help="also LLM-judge answer correctness (answer-quality ablation)")
    args = parser.parse_args()

    from src.evaluation import benchmark as bench

    if args.variants == "all":
        chosen = list(VARIANTS)
    else:
        chosen = [v.strip() for v in args.variants.split(",") if v.strip()]
        bad = [v for v in chosen if v not in VARIANTS]
        if bad:
            parser.error(f"unknown variant(s): {bad}. choose from {list(VARIANTS)} or 'all'")

    # Register the chosen variants into the benchmark's strategy registry so we
    # reuse its gold-set filtering, metrics, and CSV writer verbatim.
    for name in chosen:
        bench.STRATEGIES[name] = make_agentic_variant(**VARIANTS[name])

    run_names = list(chosen)
    if not args.no_anchors:
        run_names += [a for a in ANCHORS if a in bench.STRATEGIES]

    n = args.sample if args.sample > 0 else None
    results = bench.run_benchmark(
        strategies=run_names,
        recall_k=args.recall_k,
        ndcg_k=args.ndcg_k,
        sample_n=n,
        per_type_breakdown=args.per_type,
        subset=args.subset,
        labeled_only=args.labeled_only,
        use_ragas=args.ragas,
        judge_correctness=args.judge_correctness,
    )

    # Strip the non-metric "_per_type" key for the delta view.
    flat = {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")}
            for k, v in results.items()}
    _print_deltas(flat, baseline="abl_full" if "abl_full" in flat else run_names[0])


if __name__ == "__main__":
    main()
