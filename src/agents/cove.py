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


@dataclass
class CoVeResult:
    original_answer:  str
    verified_answer:  str
    claims:           list[Claim] = field(default_factory=list)
    n_unverified:     int         = 0
    revision_made:    bool        = False


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_DECOMPOSE_SYSTEM = (
    "You are an expert in verifying the accuracy of Vietnamese legal texts. "
    "Task: extract factual claims from the answer and generate verification "
    "questions for each claim. Only return JSON data following the required schema."

)

_REVISE_SYSTEM = (
    "You are a Vietnamese legal expert. Rewrite the answer based on the verification "
    "results. Each claim is labelled with one of three statuses:\n"
    "  ✅ [XÁC NHẬN]                 — claim is supported by the retrieved documents. Keep as-is.\n"
    "  ❌ [MÂU THUẪN VỚI VĂN BẢN]   — claim directly contradicts the documents. Remove or correct it.\n"
    "  ⚠️ [KHÔNG TÌM THẤY BẰNG CHỨNG] — no supporting evidence found. Add '[Cần xác nhận]' after it.\n"
    "Rules:\n"
    "- Preserve the structure and Vietnamese language.\n"
    "- Do not add new information not present in the documents.\n"
    "- Always cite the document number when available."
)


_MAX_CLAIMS        = 5     # max claims to extract and check
_MAX_EVIDENCE_CHARS = 800  # truncate evidence sent to revise LLM call
_MIN_ANSWER_LEN    = 80    # skip CoVe for very short answers


# ---------------------------------------------------------------------------
# Step 1: decompose answer into claims + verification questions
# ---------------------------------------------------------------------------

def _decompose(answer: str, docs: list[dict]) -> list[Claim]:
    """Ask the LLM to extract claims and verification questions."""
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

        llm    = get_llm().with_structured_output(_ClaimList)
        result = llm.invoke([
            {"role": "system", "content": _DECOMPOSE_SYSTEM},
            {"role": "user",   "content": (
                f"Câu trả lời cần kiểm tra:\n{answer}\n\n"
                f"Ngữ cảnh tài liệu (tham khảo):\n{context_snippet}\n\n"
                f"Trích xuất tối đa {_MAX_CLAIMS} khẳng định thực tế quan trọng nhất "
                f"và câu hỏi xác minh tương ứng."
            )},
        ])

        return [Claim(text=c.text, verification_q=c.verification_q)
                for c in result.claims[:_MAX_CLAIMS]]

    except Exception as exc:
        print(f"[cove] decompose failed: {exc}")
        return []


# ---------------------------------------------------------------------------
# Step 2: verify each claim via BM25 + NLI
# ---------------------------------------------------------------------------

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
            _bm25_rank_docs, _get_model, _get_label_indices,
            _DEFAULT_MODEL, _SENTENCE_THRESHOLD,
        )

        # Step a — evidence selection using verification_q
        top_docs = _bm25_rank_docs(claim.verification_q, docs, k=3)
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
        claim.supported     = claim.entailment >= _SENTENCE_THRESHOLD

    except Exception as exc:
        print(f"[cove] verify_claim failed for '{claim.text[:40]}…': {exc}")
        claim.supported = True  # fail open: don't flag if we can't check

    return claim


# ---------------------------------------------------------------------------
# Step 3: revise answer based on verification results
# ---------------------------------------------------------------------------

def _revise(
    original: str,
    question: str,
    claims:   list[Claim],
    docs:     list[dict],
) -> str:
    """Ask the LLM to rewrite the answer with unverified claims flagged."""
    try:
        from src.llm import get_llm

        # Three-way summary: supported / contradicted / no evidence
        def _claim_label(c: Claim) -> str:
            if c.supported:
                return f"✅ [XÁC NHẬN] {c.text}"
            if c.contradiction > 0.50:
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
    claims = _decompose(answer, docs)
    if not claims:
        return CoVeResult(original_answer=answer, verified_answer=answer)

    # Step 2 — verify each claim (NLI, no extra retrieval)
    claims = [_verify_claim(c, docs) for c in claims]

    n_unverified = sum(1 for c in claims if not c.supported)

    # Step 3 — revise only if something failed verification
    if n_unverified == 0:
        return CoVeResult(
            original_answer = answer,
            verified_answer = answer,
            claims          = claims,
            n_unverified    = 0,
            revision_made   = False,
        )

    verified = _revise(answer, question, claims, docs)
    revision_made = verified.strip() != answer.strip()

    return CoVeResult(
        original_answer = answer,
        verified_answer = verified,
        claims          = claims,
        n_unverified    = n_unverified,
        revision_made   = revision_made,
    )
