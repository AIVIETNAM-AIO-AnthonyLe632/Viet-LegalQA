"""LangChain @tool wrappers for retrieval strategies (used by the eval subagent)."""
from __future__ import annotations

import json
from functools import lru_cache
from langchain_core.tools import tool
from configs import config
from src.llm import get_llm


def _doc_to_dict(doc) -> dict:
    return {"page_content": doc.page_content, "metadata": doc.metadata}


@lru_cache(maxsize=1)
def _get_store():
    from src.indexing.chroma_store import get_store
    if not config.chroma.host:
        raise RuntimeError(
            "CHROMA_HOST is not set. Set CHROMA_HOST (and optionally CHROMA_PORT) to connect to the Chroma server."
        )
    return get_store()


@lru_cache(maxsize=1)
def _get_bm25():
    from src.indexing.bm25_index import BM25Index
    return BM25Index.load(config.paths.bm25_index)


@lru_cache(maxsize=1)
def _get_graph():
    from src.retrieval.graph import load_graph
    return load_graph(config.paths.graph_index)


@tool
def dense_search_tool(query: str, k: int = config.retrieval.k, metadata_filter_json: str = "") -> str:
    """
    Perform dense vector search in Chroma.
    Args:
        query: Search query string.
        k: Number of results.
        metadata_filter_json: Optional JSON string of Chroma metadata filter dict.
    Returns:
        JSON string list of {page_content, metadata} dicts.
    """
    from src.retrieval.dense import dense_search

    flt = json.loads(metadata_filter_json) if metadata_filter_json else None
    docs = dense_search(_get_store(), query, k=k, metadata_filter=flt)
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


@tool
def bm25_search_tool(query: str, k: int = config.retrieval.bm25_k) -> str:
    """
    Perform BM25 keyword search.
    Returns:
        JSON string list of {page_content, metadata} dicts.
    """
    from src.retrieval.bm25 import bm25_search

    docs = bm25_search(_get_bm25(), query, k=k)
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


@tool
def hybrid_search_tool(
    query: str,
    k: int = config.retrieval.k,
    bm25_k: int = config.retrieval.bm25_k,
    dense_k: int = config.retrieval.dense_k,
    metadata_filter_json: str = "",
) -> str:
    """
    Perform hybrid BM25 + dense retrieval with RRF fusion.
    Returns:
        JSON string list of {page_content, metadata} dicts.
    """
    from src.retrieval.hybrid import hybrid_search

    flt = json.loads(metadata_filter_json) if metadata_filter_json else None
    docs = hybrid_search(
        _get_store(), _get_bm25(), query,
        k=k, bm25_k=bm25_k, dense_k=dense_k,
        metadata_filter=flt,
    )
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


@tool
def rerank_tool(query: str, docs_json: str, k: int = config.retrieval.k) -> str:
    """
    Re-rank a list of documents with a CrossEncoder.
    Args:
        query: Original query.
        docs_json: JSON string list of {page_content, metadata} dicts.
        k: Top-k to return after reranking.
    Returns:
        JSON string list of reranked {page_content, metadata} dicts.
    """
    from langchain_core.documents import Document
    from src.retrieval.reranker import rerank

    raw = json.loads(docs_json)
    docs = [Document(page_content=d["page_content"], metadata=d["metadata"]) for d in raw]
    reranked = rerank(query, docs, k=k, model_name=config.retrieval.reranker_model)
    return json.dumps([_doc_to_dict(d) for d in reranked], ensure_ascii=False)


@tool
def graph_traverse_tool(
    query: str,
    k: int = config.retrieval.k,
    initial_k: int = 3,
    max_hops: int = config.retrieval.graph_max_hops,
) -> str:
    """
    Retrieve documents using graph-guided multi-hop retrieval.
    Seed with dense search, then expand via relationship graph edges.
    Returns:
        JSON string list of {page_content, metadata} dicts.
    """
    from src.retrieval.graph import graph_search

    # edge_types omitted on purpose: graph_search() defaults to the canonical
    # Vietnamese edge types (graph.py _EDGE_TYPES). Passing a translated/English
    # set here would match zero edges and silently degrade to dense seed search.
    docs = graph_search(
        _get_store(), _get_graph(), query,
        k=k, initial_k=initial_k, max_hops=max_hops,
    )
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


@tool
def ppr_search_tool(
    query: str,
    k: int = config.retrieval.k,
    initial_k: int = 3,
    alpha: float = 0.85,
) -> str:
    """
    Retrieve documents using Personalized PageRank over the citation graph.
    Seeds with dense search, then ranks all reachable nodes by PPR score.
    Prefer this over graph_traverse_tool when you need ranked graph results
    rather than BFS expansion.
    Returns:
        JSON string list of {page_content, metadata} dicts.
    """
    from src.retrieval.ppr import ppr_search

    # edge_types omitted on purpose: ppr_search() defaults to the canonical
    # Vietnamese edge types (graph.py _EDGE_TYPES). Passing a translated/English
    # set here would build an empty subgraph and silently fall back to dense.
    docs = ppr_search(
        _get_store(), _get_graph(), query,
        k=k, initial_k=initial_k, alpha=alpha,
    )
    return json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False)


@tool
def generate_answer_tool(query: str, docs_json: str) -> str:
    """
    Generate an answer from retrieved documents using the configured LLM.
    Args:
        query: User question.
        docs_json: JSON string list of {page_content, metadata} dicts.
    Returns:
        Generated answer string with citations.
    """
    docs_list = json.loads(docs_json)
    context_parts = []
    for i, doc in enumerate(docs_list, 1):
        meta = doc.get("metadata", {})
        # Rich source header — give the LLM each document's identity and temporal
        # status (all already in metadata) so it can cite precisely and reason
        # about validity, instead of seeing only an opaque doc_id.
        title_bits = [str(meta[k]) for k in ("doc_type", "title") if meta.get(k)]
        head = " — ".join(title_bits) if title_bits else (meta.get("doc_id") or "unknown")

        attrs = []
        if meta.get("doc_id"):
            did = str(meta["doc_id"])
            # Vietnamese legal document numbers always contain "/" (e.g. "10/2019/NĐ-CP").
            # A pure integer is a database primary key — do NOT label it as "doc_id"
            # because the LLM will cite it as the legal document number (e.g. citing
            # "169136" as "Nghị định số 169136" when the real number is in the title).
            if "/" in did or any(c.isalpha() for c in did):
                attrs.append(f"số hiệu: {did}")
            # else: skip — not a citable legal reference
        if meta.get("authority"):      attrs.append(f"cơ quan: {meta['authority']}")
        if meta.get("issue_date"):     attrs.append(f"ban hành: {meta['issue_date']}")
        if meta.get("effective_date"): attrs.append(f"hiệu lực: {meta['effective_date']}")
        if meta.get("status"):         attrs.append(f"tình trạng: {meta['status']}")
        if meta.get("parent_dieu"):    attrs.append(str(meta["parent_dieu"]))

        header = f"[{i}] {head}"
        if attrs:
            header += "\n    (" + " | ".join(attrs) + ")"
        context_parts.append(f"{header}\n{doc['page_content']}")
    context = "\n\n".join(context_parts)

    llm = get_llm()
    messages = [
        {
            "role": "system",
            "content": (
                "You are a legal assistant specializing in Vietnamese legal texts. "
                "Answer the question based ONLY on the provided legal documents. "
                "Each document header shows its type, title, issuing authority, date of "
                "issuance/effectiveness, and current validity status. "
                "When citing a document, use its TITLE or the 'số hiệu' field (e.g. "
                "'10/2019/NĐ-CP'). NEVER cite a bare integer as a document number — "
                "if a header shows only a number with no '/', that is an internal database "
                "identifier, not a legal document number. Use the title instead. "
                "TEMPORAL CONSISTENCY: a Nghị định, Thông tư, or Quyết định can only "
                "amend or implement a Luật that was ALREADY enacted (the 'ban hành' date "
                "of the amending instrument must be AFTER the Luật's effective date). "
                "If a document predates the Luật it purportedly amends, do NOT present "
                "that amendment as valid — state the inconsistency instead. "
                "SCOPE: prefer general-scope provisions for a general question. If a "
                "provision applies only to a special population (Công an nhân dân, quân "
                "đội, cán bộ công chức, or a specific province/sector), state that scope "
                "explicitly and do NOT present it as the general rule. "
                "If the information cannot be found in the documents, say so explicitly."
            ),
        },
        {
            "role": "user",
            "content": f"Tài liệu tham khảo:\n\n{context}\n\nCâu hỏi: {query}",
        },
    ]
    response = llm.invoke(messages)
    return response.content