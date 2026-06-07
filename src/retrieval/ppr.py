"""Personalized PageRank (PPR) retrieval over the Vietnamese legal citation graph.

Why PPR instead of BFS?
-----------------------
graph_search() does breadth-first traversal: every reachable node within N hops
gets equal weight.  PPR diffuses a "relevance signal" from the seed nodes through
the citation network, so documents that are *heavily linked to* the seeds score
higher than documents merely *reachable* from them.

Example: Luật A amends Luật B, Luật B cites both Luật C and Luật D.
- BFS (hop=2): all four documents get equal weight.
- PPR: Luật B scores highest (directly linked), Luật C/D score lower (one more hop).

Algorithm
---------
1. Dense-retrieve `initial_k` seed doc_ids from Chroma.
2. Build (or reuse cached) undirected subgraph filtered to allowed edge types.
3. Set personalization = {seed_id: 1/n_seeds} for seeds that exist in the graph.
4. Run nx.pagerank(subG, alpha=alpha, personalization=seed_dict).
5. Take top PPR-scored doc_ids, fetch their chunks, return top-k.

Performance
-----------
nx.pagerank uses scipy sparse matrix power iteration.
On 178K nodes / 897K edges: ~0.5–1.5 s on CPU (acceptable for graph/agentic strategies).
The filtered subgraph is cached per edge-type-set to avoid reconstruction overhead.
"""
from __future__ import annotations

import time
from functools import lru_cache

import networkx as nx
from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.retrieval.dense import dense_search
# Single source of truth for edge types AND weights lives in graph.py — both the
# weighted PageRank here and the weight-ranked BFS cap in graph.py share them, so
# they can never drift apart. nx.pagerank reads the per-edge "weight" attribute.
from src.retrieval.graph import _EDGE_TYPES, _EDGE_WEIGHTS, _DEFAULT_EDGE_WEIGHT


# ---------------------------------------------------------------------------
# Subgraph cache — rebuilt once per unique edge-type set, reused afterwards
# ---------------------------------------------------------------------------

_subgraph_cache: dict[frozenset, nx.Graph] = {}


def _get_filtered_undirected(graph: nx.DiGraph, allowed: frozenset) -> nx.Graph:
    """
    Return an undirected, edge-weighted subgraph containing only edges whose
    rel_type is in `allowed`.  Cached: building the subgraph is O(E) but only
    done once per edge-type set.  When two documents are connected by multiple
    relationship types we keep the strongest (max) weight.
    """
    if allowed not in _subgraph_cache:
        G = nx.Graph()
        for u, v, d in graph.edges(data=True):
            rel = d.get("rel_type")
            if rel not in allowed:
                continue
            w = _EDGE_WEIGHTS.get(rel, _DEFAULT_EDGE_WEIGHT)
            if G.has_edge(u, v):
                if w > G[u][v].get("weight", _DEFAULT_EDGE_WEIGHT):
                    G[u][v]["weight"] = w
            else:
                G.add_edge(u, v, weight=w)
        # Add all nodes from original graph so isolated nodes still appear
        G.add_nodes_from(graph.nodes())
        _subgraph_cache[allowed] = G
    return _subgraph_cache[allowed]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def ppr_search(
    store: Chroma,
    graph: nx.DiGraph,
    query: str,
    k: int = 5,
    initial_k: int = 3,
    alpha: float = 0.85,
    edge_types: set[str] | None = None,
    trace: list | None = None,
) -> list[Document]:
    """
    Personalized PageRank retrieval.

    Parameters
    ----------
    store : Chroma
        Vector store for fetching document chunks.
    graph : nx.DiGraph
        Vietnamese legal citation graph (load_graph output).
    query : str
        The (possibly rewritten) retrieval query.
    k : int
        Number of documents to return.
    initial_k : int
        Number of seed documents from dense retrieval.
    alpha : float
        PageRank damping factor.  0.85 is the standard default.
        Higher α = stronger preference for seed neighbourhood.
    edge_types : set[str] | None
        Allowed relationship types.  Defaults to the 11 canonical Vietnamese
        legal edge types from graph.py.
    trace : list | None
        Optional mutable list; trace steps are appended if provided.

    Returns
    -------
    list[Document]
        Up to k documents ranked by PPR score.
    """
    t0      = time.perf_counter()
    allowed = frozenset(edge_types) if edge_types else frozenset(_EDGE_TYPES)

    # ── Step 1: dense seed retrieval ───────────────────────────────────────
    seed_docs = dense_search(store, query, k=initial_k)
    seed_ids  = [d.metadata.get("doc_id", "") for d in seed_docs]

    if trace is not None:
        sample = ", ".join(s for s in seed_ids[:3] if s)
        suffix = "…" if len(seed_ids) > 3 else ""
        trace.append({
            "icon": "🔍", "label": "PPR seed search",
            "detail": f"{len(seed_docs)} seeds: {sample}{suffix}",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        })

    # ── Step 2: filter seeds to nodes that exist in the graph ──────────────
    in_graph = [s for s in seed_ids if s and s in graph]
    if not in_graph:
        # None of our seeds participate in the citation graph → fall back
        if trace is not None:
            trace.append({
                "icon": "⚠️", "label": "PPR skipped",
                "detail": "no seed nodes found in citation graph — returning dense results",
                "latency_ms": 0.0,
            })
        return seed_docs[:k]

    # ── Step 3: build / retrieve cached filtered subgraph ──────────────────
    t_ppr = time.perf_counter()
    subG  = _get_filtered_undirected(graph, allowed)

    # ── Step 4: personalized PageRank ──────────────────────────────────────
    w    = 1.0 / len(in_graph)
    pers = {s: w for s in in_graph if s in subG}

    if not pers:
        # Seeds exist in DiGraph but not in filtered subgraph → fall back
        return seed_docs[:k]

    try:
        scores = nx.pagerank(
            subG,
            alpha      = alpha,
            personalization = pers,
            weight     = "weight",
            max_iter   = 100,
            tol        = 1e-6,
        )
    except nx.PowerIterationFailedConvergence:
        # Retry with looser tolerance
        scores = nx.pagerank(
            subG,
            alpha      = alpha,
            personalization = pers,
            weight     = "weight",
            max_iter   = 300,
            tol        = 1e-4,
        )

    ppr_ms = round((time.perf_counter() - t_ppr) * 1000, 1)

    # ── Step 5: rank by PPR score, fetch chunks, and PRESERVE PPR ORDER ──────
    # The previous implementation prepended all dense seeds and then re-ranked
    # the graph-discovered docs by *dense* similarity — so the PPR scores only
    # ever *selected* candidates and never *ordered* them, and seeds crowded out
    # higher-scoring graph nodes before the [:k] slice. Now the final ordering is
    # the PPR ranking itself: a strongly-linked graph node can outrank a weakly
    # connected seed, which is the entire point of running PageRank.
    ranked   = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ppr_rank = {doc_id: i for i, (doc_id, _) in enumerate(ranked)}
    seed_set = set(seed_ids)

    # Top doc_ids by PPR score (seeds and discovered alike). Seeds already have
    # chunks fetched; only fetch the rest.
    top_ids    = [n for n, _ in ranked[:max(k * 3, k)] if n]
    need_fetch = [n for n in top_ids if n not in seed_set]

    pool: list[Document] = list(seed_docs)
    if need_fetch:
        fetched = dense_search(
            store, query,
            k               = max(k * 3, len(need_fetch)),
            metadata_filter = {"doc_id": {"$in": need_fetch}},
        )
        pool.extend(fetched)

    # Deduplicate by doc_id + chunk (keep first occurrence).
    seen:   set[str]        = set()
    deduped: list[Document] = []
    for doc in pool:
        key = (
            f"{doc.metadata.get('doc_id', '')}"
            f"_{doc.metadata.get('chunk_index', 0)}"
        )
        if key not in seen:
            seen.add(key)
            deduped.append(doc)

    # Reorder by the doc_id's PPR rank. Stable sort keeps multiple chunks of the
    # same document in their fetched (dense-relevance) order. doc_ids with no PPR
    # score sink to the end without being dropped.
    _unranked = len(ppr_rank) + 1
    deduped.sort(key=lambda d: ppr_rank.get(d.metadata.get("doc_id", ""), _unranked))

    # Expose the PPR score on each returned doc (mirrors reranker's rerank_score)
    # so downstream retrieval-confidence / routing can use the graph signal
    # instead of discarding it. doc_ids with no PPR score get 0.0.
    for doc in deduped:
        doc.metadata["ppr_score"] = float(scores.get(doc.metadata.get("doc_id", ""), 0.0))

    result = deduped[:k]

    if trace is not None:
        top3_scores = ", ".join(f"{n}={s:.4f}" for n, s in ranked[:3])
        n_graph     = sum(1 for d in result
                          if d.metadata.get("doc_id", "") not in seed_set)
        trace.append({
            "icon": "📡", "label": "Personalized PageRank",
            "detail": (
                f"α={alpha} | top scores: [{top3_scores}] | "
                f"{n_graph}/{len(result)} graph-ranked docs (PPR-ordered)"
            ),
            "latency_ms": ppr_ms,
        })

    return result
