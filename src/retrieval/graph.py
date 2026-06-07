"""Graph-based multi-hop retrieval using the relationships NetworkX graph."""
from __future__ import annotations

import pickle
from pathlib import Path
import networkx as nx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.retrieval.dense import dense_search


_EDGE_TYPES = {
    "Văn bản căn cứ",
    "Văn bản dẫn chiếu",
    "Văn bản sửa đổi",
    "Văn bản được sửa đổi",
    "Văn bản bổ sung",
    "Văn bản được bổ sung",
    "Văn bản hết hiệu lực",
    "Văn bản quy định hết hiệu lực",
    "Văn bản HD, QĐ chi tiết",
    "Văn bản được HD, QĐ chi tiết",
    "Văn bản liên quan khác",
}

# Per-relationship importance — used to RANK neighbours before capping the BFS
# frontier, so the cap deterministically keeps the strongest legal links
# (amendments/supplements) rather than an arbitrary subset of a Python set.
# (Mirrors the weights in ppr.py; kept here too to avoid a circular import.)
_EDGE_WEIGHTS: dict[str, float] = {
   "Văn bản sửa đổi": 3.0,
    "Văn bản được sửa đổi": 3.0,
    "Văn bản bổ sung": 2.8,
    "Văn bản được bổ sung": 2.8,

    "Văn bản hết hiệu lực": 3.0,
    "Văn bản quy định hết hiệu lực": 3.0,
    "Văn bản bị hết hiệu lực 1 phần": 2.5,
    "Văn bản quy định hết hiệu lực 1 phần": 2.5,
    "Văn bản đình chỉ": 2.5,
    "Văn bản bị đình chỉ": 2.5,
    "Văn bản đình chỉ 1 phần": 2.2,
    "Văn bản bị đình chỉ 1 phần": 2.2,

    "Văn bản HD, QĐ chi tiết": 2.0,
    "Văn bản được HD, QĐ chi tiết": 2.0,

    "Văn bản dẫn chiếu": 1.5,
    "Văn bản căn cứ": 0.8,
    "Văn bản liên quan khác": 0.3,
}
_DEFAULT_EDGE_WEIGHT = 1.0

# Performance guard-rails
# ─────────────────────────────────────────────────────────────────────────────
# Without caps the BFS expands exponentially: 3 seeds → ~20 hop-1 nodes →
# ~200 hop-2 nodes. Then dense_search(metadata_filter={"doc_id":{"$in":[…200]}})
# forces Chroma to scan every vector and check ID membership — O(n_vectors ×
# n_ids) — which is catastrophic on a 178 K-node / 897 K-edge graph.
#
# _MAX_FRONTIER_PER_HOP  caps the BFS frontier at each hop level.
# _MAX_EXTRA_NODES       caps the $in filter before the Chroma fetch.
#   Nodes are kept in BFS-discovery order (hop-1 before hop-2), so the most
#   relevant neighbours are always included.
_MAX_FRONTIER_PER_HOP = 50
_MAX_EXTRA_NODES      = 40


def build_graph(relationships: list[dict], save_path: str | None = None) -> nx.DiGraph:
    """Build a directed graph from the HF relationships config rows."""
    G = nx.DiGraph()
    for row in relationships:
        src = str(row.get("doc_id", ""))
        dst = str(row.get("other_doc_id", ""))
        rel_type = row.get("relationship", "")
        if src and dst:
            G.add_edge(src, dst, rel_type=rel_type)
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(G, f)
    return G


def load_graph(path: str) -> nx.DiGraph:
    with open(path, "rb") as f:
        return pickle.load(f)


def graph_search(
    store: Chroma,
    graph: nx.DiGraph,
    query: str,
    k: int = 5,
    initial_k: int = 3,
    max_hops: int = 2,
    edge_types: set[str] | None = None,
    trace: list | None = None,
) -> list[Document]:
    """
    1. Dense-retrieve `initial_k` seed documents.
    2. Traverse the relationship graph up to `max_hops` hops.
    3. Dense-retrieve chunks for each reachable doc_id.
    4. Return the top-k merged results.
    """
    allowed = edge_types or _EDGE_TYPES

    seed_docs = dense_search(store, query, k=initial_k)
    seed_ids  = {d.metadata.get("doc_id", "") for d in seed_docs}

    if trace is not None:
        sample = ", ".join(list(seed_ids)[:3])
        suffix = "…" if len(seed_ids) > 3 else ""
        trace.append({
            "icon": "🔍", "label": "Dense seed search",
            "detail": f"{len(seed_docs)} seed nodes: {sample}{suffix}",
            "latency_ms": 0,
        })

    # BFS — track discovery order (list) so we can cap the $in filter while
    # still preferring hop-1 nodes over hop-2 nodes.
    reachable: set[str]       = set(seed_ids)
    extra_ordered: list[str]  = []   # non-seed nodes in BFS discovery order
    frontier                  = set(seed_ids)

    for hop in range(max_hops):
        # neighbour → strongest edge weight seen on the way to it. Using a dict
        # (not a set) lets us rank neighbours deterministically before capping.
        next_weight:     dict[str, float] = {}
        edge_types_seen: set[str]         = set()

        for node in frontier:
            if node not in graph:
                continue
            for _, neighbor, data in graph.out_edges(node, data=True):
                rel = data.get("rel_type", "")
                if rel in allowed and neighbor not in reachable:
                    w = _EDGE_WEIGHTS.get(rel, _DEFAULT_EDGE_WEIGHT)
                    if w > next_weight.get(neighbor, 0.0):
                        next_weight[neighbor] = w
                    edge_types_seen.add(rel)
            for neighbor, _, data in graph.in_edges(node, data=True):
                rel = data.get("rel_type", "")
                if rel in allowed and neighbor not in reachable:
                    w = _EDGE_WEIGHTS.get(rel, _DEFAULT_EDGE_WEIGHT)
                    if w > next_weight.get(neighbor, 0.0):
                        next_weight[neighbor] = w
                    edge_types_seen.add(rel)

        # ── Deterministic cap: rank by edge weight desc, then doc_id asc ───
        # Previously this sliced a Python set, so WHICH neighbours survived the
        # cap varied run-to-run (set iteration order) — making graph/agentic
        # benchmark results non-reproducible. Now the ordering is fully
        # deterministic and keeps the strongest-linked neighbours first.
        raw_frontier_size = len(next_weight)
        ordered = sorted(next_weight.items(), key=lambda kv: (-kv[1], str(kv[0])))
        if raw_frontier_size > _MAX_FRONTIER_PER_HOP:
            ordered = ordered[:_MAX_FRONTIER_PER_HOP]
        next_frontier = [n for n, _ in ordered]   # deterministic list

        reachable     |= set(next_frontier)
        extra_ordered += [n for n in next_frontier if n not in seed_ids]
        frontier       = next_frontier

        if trace is not None:
            if next_frontier:
                rels   = ", ".join(list(edge_types_seen)[:2])
                suffix = "…" if len(edge_types_seen) > 2 else ""
                cap_note = (f" (capped {raw_frontier_size}→{len(next_frontier)})"
                            if raw_frontier_size > _MAX_FRONTIER_PER_HOP else "")
                trace.append({
                    "icon": "🕸️", "label": f"Graph hop {hop + 1}",
                    "detail": f"+{len(next_frontier)} nodes via [{rels}{suffix}]{cap_note}",
                    "latency_ms": 0,
                })
            else:
                trace.append({
                    "icon": "🕸️", "label": f"Graph hop {hop + 1}",
                    "detail": "no new nodes — frontier exhausted",
                    "latency_ms": 0,
                })
        if not frontier:
            break

    # ── Fetch expanded nodes (cap $in filter to _MAX_EXTRA_NODES) ─────────
    all_docs: list[Document] = list(seed_docs)
    n_total_extra = len(extra_ordered)
    capped_extra  = extra_ordered[:_MAX_EXTRA_NODES]   # hop-1 first, then hop-2

    if capped_extra:
        id_filter  = {"doc_id": {"$in": capped_extra}}
        extra_docs = dense_search(store, query, k=k * 2, metadata_filter=id_filter)
        all_docs.extend(extra_docs)
        if trace is not None:
            cap_note = (f" (capped to {_MAX_EXTRA_NODES}/{n_total_extra})"
                        if n_total_extra > _MAX_EXTRA_NODES else "")
            trace.append({
                "icon": "📥", "label": "Fetch expanded nodes",
                "detail": f"{len(extra_docs)} docs from {len(capped_extra)} nodes{cap_note}",
                "latency_ms": 0,
            })

    seen:   set[str]       = set()
    deduped: list[Document] = []
    for doc in all_docs:
        key = f"{doc.metadata.get('doc_id', '')}_{doc.metadata.get('chunk_index', 0)}"
        if key not in seen:
            seen.add(key)
            deduped.append(doc)

    result = deduped[:k]
    if trace is not None:
        trace.append({
            "icon": "📄", "label": "Graph result",
            "detail": f"{len(result)} docs from {len(reachable)} total reachable nodes",
            "latency_ms": 0,
        })

    return result