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
from src.retrieval.graph import _EDGE_TYPES   # reuse the canonical edge-type set


# ---------------------------------------------------------------------------
# Subgraph cache — rebuilt once per unique edge-type set, reused afterwards
# ---------------------------------------------------------------------------

_subgraph_cache: dict[frozenset, nx.Graph] = {}


def _get_filtered_undirected(graph: nx.DiGraph, allowed: frozenset) -> nx.Graph:
    """
    Return an undirected subgraph containing only edges whose rel_type is in
    `allowed`.  Cached: building the subgraph is O(E) but only done once.
    """
    if allowed not in _subgraph_cache:
        edges = [
            (u, v)
            for u, v, d in graph.edges(data=True)
            if d.get("rel_type") in allowed
        ]
        G = nx.Graph()
        G.add_edges_from(edges)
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
            max_iter   = 100,
            tol        = 1e-6,
        )
    except nx.PowerIterationFailedConvergence:
        # Retry with looser tolerance
        scores = nx.pagerank(
            subG,
            alpha      = alpha,
            personalization = pers,
            max_iter   = 300,
            tol        = 1e-4,
        )

    ppr_ms = round((time.perf_counter() - t_ppr) * 1000, 1)

    # ── Step 5: rank and fetch ──────────────────────────────────────────────
    seed_set = set(seed_ids)
    ranked   = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # Prefer nodes NOT in the initial seed set (they're the graph-discovered ones)
    new_nodes   = [n for n, _ in ranked if n not in seed_set][:k]
    # Also consider top-scoring seeds in case they rank highly
    all_top     = [n for n, _ in ranked][:k * 3]

    extra_ids   = [n for n in new_nodes if n]
    result_docs = list(seed_docs)

    if extra_ids:
        extra = dense_search(
            store, query,
            k               = k * 2,
            metadata_filter = {"doc_id": {"$in": extra_ids}},
        )
        result_docs.extend(extra)

    # Deduplicate, preserve PPR-score order implicitly (seeds first, then by order)
    seen:   set[str]       = set()
    deduped: list[Document] = []
    for doc in result_docs:
        key = (
            f"{doc.metadata.get('doc_id', '')}"
            f"_{doc.metadata.get('chunk_index', 0)}"
        )
        if key not in seen:
            seen.add(key)
            deduped.append(doc)

    result = deduped[:k]

    if trace is not None:
        top3_scores = ", ".join(
            f"{n}={s:.4f}" for n, s in ranked[:3]
        )
        trace.append({
            "icon": "📡", "label": "Personalized PageRank",
            "detail": (
                f"α={alpha} | top scores: [{top3_scores}] | "
                f"{len(new_nodes)} new nodes discovered → {len(result)} docs"
            ),
            "latency_ms": ppr_ms,
        })

    return result
