"""Grounded LLM reasoner for multi-issue Vietnamese legal questions.

Sits between grounded retrieval and the answer. For a COMPOUND / reasoning
question it:
  1. decomposes the question into its legal sub-issues,
  2. reasons through each one **grounded only in the retrieved evidence**
     (applicable provision → apply to the facts → conclude, citing doc_ids),
  3. synthesises one coherent answer.

For atomic factual / citation questions it falls back to the fast single-shot
grounded generation (no extra LLM cost).

Grounding discipline (so it composes with CoVe + the answer gate, not fights
them): it must reason ONLY over the provided documents and cite doc numbers; if
the evidence doesn't cover a sub-issue it must say so for that issue rather than
invent law. The resulting answer still flows through CoVe (which annotates
ungrounded claims) and the gate (answer / hedge / reject) — the reasoner adds
structured *reasoning*, RAG remains the *grounding*.
"""
from __future__ import annotations

import json

# Flip to False to always use single-shot generation (disables the reasoner).
ENABLE_REASONER = True

_REASONER_SYSTEM = (
    "You are a Vietnamese legal reasoner. Answer USING ONLY the provided "
    "documents — do not rely on outside knowledge. For EACH legal sub-issue: "
    "(a) state the applicable provision and cite its document number/title, "
    "(b) apply it to the specific facts in the question, (c) give a clear "
    "conclusion. If the documents do not cover a sub-issue, state "
    "'Không tìm thấy căn cứ trong tài liệu được cung cấp' for that issue and do "
    "NOT invent a rule. "
    "SCOPE: cite the provision that actually matches the population in the "
    "question — a provision restricted to a special group or sector (e.g. Công an "
    "nhân dân, quân đội, cán bộ công chức, a specific ngành/địa phương) controls "
    "for that group, but do NOT generalise it to everyone else; conversely, if the "
    "question concerns the general population, do not substitute a special-group "
    "provision for it. State the provision's scope explicitly. After addressing "
    "the sub-issues, give a short synthesised "
    "conclusion. Answer in Vietnamese and cite document numbers throughout."
)


def _format_context(docs: list[dict]) -> str:
    """Compact, citation-friendly rendering of the retrieved evidence."""
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.get("metadata", {}) or {}
        head_bits = [str(m[k]) for k in ("doc_type", "title") if m.get(k)]
        head = " — ".join(head_bits) if head_bits else (m.get("doc_id") or "unknown")
        attrs = []
        if m.get("doc_id"):     attrs.append(f"doc_id: {m['doc_id']}")
        if m.get("issue_date"): attrs.append(f"ban hành: {m['issue_date']}")
        if m.get("status"):     attrs.append(f"tình trạng: {m['status']}")
        if m.get("parent_dieu"): attrs.append(str(m["parent_dieu"]))
        header = f"[{i}] {head}" + (f"  ({' | '.join(attrs)})" if attrs else "")
        parts.append(f"{header}\n{d.get('page_content', '')}")
    return "\n\n".join(parts)


def _single_shot(question: str, docs: list[dict]) -> str:
    """The existing fast grounded generation (one LLM call)."""
    from src.tools.retrieval_tools import generate_answer_tool
    return generate_answer_tool.invoke({
        "query":     question,
        "docs_json": json.dumps(docs, ensure_ascii=False),
    })


def reason_and_answer(question: str, docs: list[dict], analysis=None) -> str:
    """Produce a grounded answer, using the structured reasoner for compound
    questions and single-shot generation otherwise. Never raises — any failure
    degrades to single-shot generation."""
    if not ENABLE_REASONER or not docs:
        return _single_shot(question, docs)

    try:
        from src.retrieval.decompose import is_compound, decompose_query
        # Atomic factual/citation question → fast path, no reasoning overhead.
        if not is_compound(question, analysis):
            return _single_shot(question, docs)

        subs = decompose_query(question)
        if len(subs) < 2:
            return _single_shot(question, docs)

        from src.llm import get_llm
        sub_block = "\n".join(f"{i}. {s}" for i, s in enumerate(subs, 1))
        context   = _format_context(docs)
        resp = get_llm().invoke([
            {"role": "system", "content": _REASONER_SYSTEM},
            {"role": "user", "content": (
                f"Câu hỏi/tình huống:\n{question}\n\n"
                f"Các vấn đề pháp lý cần giải quyết:\n{sub_block}\n\n"
                f"Tài liệu tham khảo:\n{context}\n\n"
                f"Hãy lập luận từng vấn đề dựa trên tài liệu rồi đưa ra kết luận tổng hợp."
            )},
        ])
        answer = (resp.content or "").strip()
        return answer or _single_shot(question, docs)
    except Exception as exc:
        print(f"[reasoner] failed, using single-shot generation: {exc}")
        return _single_shot(question, docs)
