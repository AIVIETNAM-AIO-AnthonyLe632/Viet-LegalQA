"""Chain-of-Verification (CoVe) critic for Vietnamese legal QA.

What it does
------------
After the RAG pipeline generates an answer, CoVe acts as a self-critic:

  1. Decompose   — LLM extracts each factual claim + writes a verification question.
  2. Verify      — For each verification question, do a lightweight BM25 retrieval
                   and NLI-check whether the supporting evidence is present.
  3. Revise      — A second LLM call rewrites the answer:
                     • Verified claims are left unchanged.
                     • Unverified claims are flagged with [Cần xác nhận].
                     • Contradicted claims are removed or corrected.

Why two LLM calls and not one?
  Decomposition and revision need different reasoning modes.  If you merge them
  the LLM tends to skip verification and just paraphrase the original answer.

Cost
----
  • 2 LLM calls (decompose + revise) + N × BM25 searches (N ≈ 3–5 claims)
  • BM25 is free; the two LLM calls are the dominant cost.
  • If n_unverified == 0 the revision LLM call is skipped.

Usage
-----
    from src.agents.cove import chain_of_verification

    result = chain_of_verification(answer, question, docs)
    if result.revision_made:
        answer = result.verified_answer
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    text:           str             # verbatim claim extracted from the answer
    verification_q: str             # verification question formed by the LLM
    supported:      bool  = False   # True if evidence found + NLI entailed
    evidence:       str   = ""      # best supporting chunk (truncated)
    # Full NLI distribution (Fix 3/4) — distinguish "not proven" vs "contradicted"
    entailment:     float = 0.0     # probability premise entails claim
    contradiction:  float = 0.0     # probability premise contradicts claim
    neutral:        float = 0.0     # probability no strong relationship

    @property
    def status(self) -> str:
        """Three-way verdict: 'supported' | 'contradicted' | 'not_proven'.

        Uses the NLI model's PREDICTED CLASS (argmax over entailment / neutral /
        contradiction) — the standard, calibration-free decision rule for an NLI
        classifier. No arbitrary probability cutoff: 'supported' = entailment is
        the model's top class, 'contradicted' = contradiction is, otherwise the
        documents are silent ('not_proven').
        """
        e, n, c = self.entailment, self.neutral, self.contradiction
        if e >= n and e >= c:
            return "supported"
        if c >= n and c >= e:
            return "contradicted"
        return "not_proven"


@dataclass
class CoVeResult:
    original_answer:  str
    verified_answer:  str
    claims:           list[Claim] = field(default_factory=list)
    n_unverified:     int         = 0
    revision_made:    bool        = False

    # ── Three-way aggregates (legal QA: contradicted ≠ merely unproven) ──────
    n_supported:      int   = 0
    n_contradicted:   int   = 0
    n_not_proven:     int   = 0
    support_rate:     float = 0.0   # n_supported / n_claims  (0 if no claims)
    avg_entailment:   float = 0.0   # mean entailment probability across claims
    should_abstain:   bool  = False # claim-level abstention recommendation


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_DECOMPOSE_SYSTEM = (
    "You are an expert in verifying Vietnamese legal answers. "
    "Task: extract the factual claims from the answer and write one verification "
    "question per claim. "
    "Each verification question MUST be self-contained — carry over every fact "
    "from the original question and the claim that is needed to judge it: any "
    "document numbers or citations, điều/khoản, dates or time points, the parties "
    "involved, and any decisive conditions or qualifiers. Do NOT reduce a claim to "
    "a generic question that omits the facts which determine the answer: if the "
    "answer depends on a particular document, date, party, or condition, that "
    "detail must appear in the verification question. "
    "Only return JSON following the required schema."
)

_REVISE_SYSTEM = (
    "You are a Vietnamese legal expert. Lightly revise the answer using the "
    "verification results. Your PRIMARY job is to keep answering the user's "
    "question — preserve the substance, structure, and the direct answer. "
    "Each claim carries one of three statuses:\n"
    "  ✅ [XÁC NHẬN]                 — supported by the documents. Keep as-is.\n"
    "  ❌ [MÂU THUẪN VỚI VĂN BẢN]   — directly contradicts the documents. Correct it to "
    "match the documents (or remove it if it cannot be corrected).\n"
    "  ⚠️ [KHÔNG TÌM THẤY BẰNG CHỨNG] — not found in the retrieved documents. KEEP the "
    "statement and simply append '[Cần xác nhận]' right after it.\n"
    "STRICT rules:\n"
    "- Do NOT delete or water down a statement just because it is unverified, and do "
    "NOT replace content with remarks about lack of evidence (never write phrases "
    "like 'không có thông tin xác nhận…' / 'không có bằng chứng…'). Only the "
    "[Cần xác nhận] tag may be added.\n"
    "- Fix ONLY the ❌ contradicted claims; leave everything else as written.\n"
    "- Keep the answer in Vietnamese and cite the document number when available."
)


_MAX_CLAIMS        = 5     # max claims to extract and check
_MAX_EVIDENCE_CHARS = 800  # truncate evidence sent to revise LLM call
_MIN_ANSWER_LEN    = 80    # skip CoVe for very short answers

# Claim status (supported / contradicted / not_proven) is decided by the NLI
# model's predicted class (argmax) in Claim.status — no probability cutoff.
#
# _MIN_SUPPORT_RATE below is a legacy field still produced for reporting; the
# actual accept/hedge/abstain decision now lives in src/agents/answer_gate.py
# (a graduated, cost-sensitive policy), not in CoVe.
_MIN_SUPPORT_RATE = 0.40

# CoVe is annotate-only by default: it verifies each claim (NLI → status, used
# for XAI + flags) and DETERMINISTICALLY appends a verification note listing the
# claims not grounded in the retrieved documents — it never lets the (unreliable)
# NLI signal drive an LLM rewrite that could damage a correct answer. Set this to
# True to re-enable the legacy LLM rewrite (only after the NLI/contradiction
# signal is calibrated and trustworthy).
ENABLE_REWRITE = False


def _aggregate_claims(claims: list[Claim]) -> dict:
    """Compute three-way counts, support rate, mean entailment, and the
    claim-level abstention recommendation from a verified claim list."""
    total = len(claims)
    if total == 0:
        return dict(
            n_supported=0, n_contradicted=0, n_not_proven=0,
            support_rate=0.0, avg_entailment=0.0, should_abstain=False,
        )
    n_sup = sum(c.status == "supported"    for c in claims)
    n_con = sum(c.status == "contradicted" for c in claims)
    n_np  = sum(c.status == "not_proven"   for c in claims)
    support_rate = round(n_sup / total, 3)
    avg_ent      = round(sum(c.entailment for c in claims) / total, 3)
    should_abstain = (n_con > 0) or (support_rate < _MIN_SUPPORT_RATE)
    return dict(
        n_supported=n_sup, n_contradicted=n_con, n_not_proven=n_np,
        support_rate=support_rate, avg_entailment=avg_ent,
        should_abstain=should_abstain,
    )


# ---------------------------------------------------------------------------
# Step 1: decompose answer into claims + verification questions
# ---------------------------------------------------------------------------

def _decompose(answer: str, docs: list[dict], question: str = "") -> list[Claim]:
    """Ask the LLM to extract claims and verification questions.

    `question` (the original user question/scenario) is included so the LLM can
    keep its operative facts in each verification question — see _DECOMPOSE_SYSTEM.
    """
    try:
        from pydantic import BaseModel, Field
        from src.llm import get_llm

        class _ClaimItem(BaseModel):
            text:           str = Field(..., description="Khẳng định thực tế từ câu trả lời")
            verification_q: str = Field(..., description="Câu hỏi xác minh khẳng định này")

        class _ClaimList(BaseModel):
            claims: list[_ClaimItem] = Field(
                ..., description=f"Danh sách tối đa {_MAX_CLAIMS} khẳng định"
            )

        # Give the LLM a short context snippet so it can form grounded questions
        context_snippet = "\n".join(
            d["page_content"][:300] for d in docs[:3]
        )

        question_block = f"Câu hỏi/tình huống gốc:\n{question}\n\n" if question else ""
        llm    = get_llm().with_structured_output(_ClaimList)
        result = llm.invoke([
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user",   "content": (
                f"{question_block}"
                f"Câu trả lời cần kiểm tra:\n{answer}\n\n"
                f"Ngữ cảnh tài liệu (tham khảo):\n{context_snippet}\n\n"
                f"Trích xuất tối đa {_MAX_CLAIMS} khẳng định thực tế quan trọng nhất "
                f"và câu hỏi xác minh tương ứng. Giữ nguyên các dữ kiện quyết định "
                f"(số hiệu văn bản, điều/khoản, mốc thời gian, điều kiện) trong mỗi câu hỏi xác minh."
            )},
        ])

        return [Claim(text=c.text, verification_q=c.verification_q)
                for c in result.claims[:_MAX_CLAIMS]]

    except Exception as exc:
        print(f"[cove] decompose failed: {exc}")
        return []


# ---------------------------------------------------------------------------
# Step 2: verify each claim via reranked-evidence + NLI
# ---------------------------------------------------------------------------

def _select_evidence(query: str, docs: list[dict], k: int = 3) -> list[dict]:
    """Pick the k documents most relevant to `query` for use as the NLI premise.

    Uses the CrossEncoder reranker (query–document relevance) rather than BM25
    bag-of-words overlap — whitespace BM25 is weak on Vietnamese and often misses
    the chunk that actually contains the claim's source article, which then makes
    the NLI model false-contradict a correct claim. Falls back to BM25 if the
    reranker is unavailable, so verification never crashes.
    """
    if not docs:
        return []
    try:
        from langchain_core.documents import Document
        from src.retrieval.reranker import rerank
        objs   = [Document(page_content=d.get("page_content", ""),
                           metadata=d.get("metadata", {})) for d in docs]
        ranked = rerank(query, objs, k=k)
        return [{"page_content": r.page_content, "metadata": r.metadata} for r in ranked]
    except Exception as exc:
        print(f"[cove] reranker evidence selection failed, using BM25: {exc}")
        from src.agents.faithfulness import _bm25_rank_docs
        return _bm25_rank_docs(query, docs, k=k)


def _verify_claim(claim: Claim, docs: list[dict]) -> Claim:
    """
    Check one claim by:
      a) Rank the retrieved docs by BM25-style overlap with the VERIFICATION
         QUESTION (not the claim text). Using the question gives better
         evidence selection — the question is formulated specifically to test
         the claim, so matching docs answer it directly.
      b) NLI check: does the top-k evidence entail the claim?
      c) Record all three NLI scores so _revise() can distinguish:
           • high contradiction → answer conflicts with the law
           • high neutral       → claim not found in retrieved docs
           • high entailment    → claim is supported
    """
    try:
        from src.agents.faithfulness import (
            _get_model, _get_label_indices, _DEFAULT_MODEL,
        )

        # Step a — evidence selection. Use the CrossEncoder reranker (not BM25
        # bag-of-words) so the premise actually contains the claim's source
        # provision: if the right article isn't in the premise, the NLI model
        # tends to false-CONTRADICT a correct claim instead of saying neutral.
        top_docs = _select_evidence(claim.verification_q, docs, k=3)
        budget   = max(200, _MAX_EVIDENCE_CHARS // max(len(top_docs), 1))
        evidence = " ".join(d["page_content"][:budget] for d in top_docs)
        claim.evidence = evidence[:_MAX_EVIDENCE_CHARS]

        # Step b/c — NLI: all three scores
        model = _get_model(_DEFAULT_MODEL)
        ent_idx, neu_idx, con_idx = _get_label_indices(model)
        row = model.predict([(evidence, claim.text)], apply_softmax=True)[0]

        claim.entailment    = round(float(row[ent_idx]), 3)
        claim.neutral       = round(float(row[neu_idx]), 3)
        claim.contradiction = round(float(row[con_idx]), 3)
        # Supported = entailment is the NLI model's predicted class (argmax),
        # not an arbitrary probability cutoff. Matches Claim.status.
        claim.supported = (claim.entailment >= claim.neutral
                           and claim.entailment >= claim.contradiction)

    except Exception as exc:
        print(f"[cove] verify_claim failed for '{claim.text[:40]}…': {exc}")
        # Fail CLOSED: an unverifiable claim must never count as supported. For
        # legal QA a false "verified" is far worse than an unnecessary flag.
        # Force neutral so argmax → 'not_proven' (the safe no-evidence path).
        claim.supported    = False
        claim.entailment   = 0.0
        claim.contradiction = 0.0
        claim.neutral      = 1.0

    return claim


# ---------------------------------------------------------------------------
# Step 3: annotate (default) — or legacy LLM revise (behind ENABLE_REWRITE)
# ---------------------------------------------------------------------------

def _annotate(answer: str, claims: list[Claim]) -> str:
    """Deterministically append a CoVe verification note to the answer.

    NLI is advisory here: it only LABELS each claim (supported / not_proven /
    contradicted). We never rewrite the answer with the LLM (which risks turning
    a correct answer into a defensive non-answer). Instead we keep the original
    answer verbatim and list the claims NOT grounded in the retrieved documents —
    this is CoVe's defence against ungrounded / "evidence-does-not-exist" claims:
    they are surfaced for the reader, not silently presented as fact.
    """
    not_proven   = [c for c in claims if c.status == "not_proven"]
    contradicted = [c for c in claims if c.status == "contradicted"]
    if not not_proven and not contradicted:
        return answer

    n_sup = sum(1 for c in claims if c.status == "supported")
    lines = [answer, "", "──────────",
             f"🔎 Kiểm chứng (CoVe): {n_sup}/{len(claims)} khẳng định được xác nhận "
             f"bởi tài liệu được truy xuất."]
    if not_proven:
        lines.append("⚠️ [Cần xác nhận] — chưa tìm thấy bằng chứng trong tài liệu cho:")
        lines += [f"   • {c.text}" for c in not_proven]
    if contradicted:
        lines.append("❗ Có thể mâu thuẫn với tài liệu — hãy đối chiếu trực tiếp văn bản gốc:")
        lines += [f"   • {c.text}" for c in contradicted]
    return "\n".join(lines)


def _revise(
    original: str,
    question: str,
    claims:   list[Claim],
    docs:     list[dict],
) -> str:
    """Ask the LLM to rewrite the answer with unverified claims flagged."""
    try:
        from src.llm import get_llm

        # Three-way summary driven by the NLI predicted class (Claim.status),
        # so the flags and the metric can never disagree.
        def _claim_label(c: Claim) -> str:
            s = c.status
            if s == "supported":
                return f"✅ [XÁC NHẬN] {c.text}"
            if s == "contradicted":
                return f"❌ [MÂU THUẪN VỚI VĂN BẢN] {c.text}"
            return f"⚠️ [KHÔNG TÌM THẤY BẰNG CHỨNG] {c.text}"

        claim_summary = "\n".join(_claim_label(c) for c in claims)
        context = "\n\n".join(
            d["page_content"][:400] for d in docs[:4]
        )

        llm  = get_llm()
        resp = llm.invoke([
            {"role": "system", "content": _REVISE_SYSTEM},
            {"role": "user",   "content": (
                f"Câu hỏi gốc: {question}\n\n"
                f"Câu trả lời nháp:\n{original}\n\n"
                f"Kết quả xác minh:\n{claim_summary}\n\n"
                f"Tài liệu tham khảo:\n{context}\n\n"
                f"Viết lại câu trả lời đã được xác minh:"
            )},
        ])
        return resp.content.strip() or original

    except Exception as exc:
        print(f"[cove] revise failed: {exc}")
        return original


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chain_of_verification(
    answer:   str,
    question: str,
    docs:     list[dict],
) -> CoVeResult:
    """
    Run Chain-of-Verification on a generated answer.

    Parameters
    ----------
    answer : str
        The LLM-generated answer to verify.
    question : str
        The original user question (used as context for the revision LLM call).
    docs : list[dict]
        Retrieved documents as {"page_content": str, "metadata": dict}.
        These are used as the evidence base — no extra retrieval is performed.

    Returns
    -------
    CoVeResult
        .revision_made = True  → use .verified_answer instead of original
        .claims        = detailed per-claim verification results
    """
    # Skip for very short answers — nothing to meaningfully decompose
    if not answer or not docs or len(answer) < _MIN_ANSWER_LEN:
        return CoVeResult(
            original_answer = answer,
            verified_answer = answer,
        )

    # Step 1 — decompose
    claims = _decompose(answer, docs, question=question)
    if not claims:
        return CoVeResult(original_answer=answer, verified_answer=answer)

    # Step 2 — verify each claim (NLI, no extra retrieval)
    claims = [_verify_claim(c, docs) for c in claims]

    n_unverified   = sum(1 for c in claims if not c.supported)
    n_contradicted = sum(1 for c in claims if c.status == "contradicted")
    agg            = _aggregate_claims(claims)

    # Everything supported → answer unchanged.
    if n_unverified == 0:
        return CoVeResult(
            original_answer = answer,
            verified_answer = answer,
            claims          = claims,
            n_unverified    = 0,
            revision_made   = False,
            **agg,
        )

    # Step 3 — DEFAULT: deterministically annotate the answer with the claims not
    # grounded in the documents (NLI advisory only — no LLM rewrite). The legacy
    # LLM rewrite is gated behind ENABLE_REWRITE and only runs on contradictions.
    if ENABLE_REWRITE and n_contradicted > 0:
        verified = _revise(answer, question, claims, docs)
    else:
        verified = _annotate(answer, claims)
    revision_made = verified.strip() != answer.strip()

    return CoVeResult(
        original_answer = answer,
        verified_answer = verified,
        claims          = claims,
        n_unverified    = n_unverified,
        revision_made   = revision_made,
        **agg,
    )
