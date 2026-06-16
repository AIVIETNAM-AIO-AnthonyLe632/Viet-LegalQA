"""Chain-of-Verification (CoVe) critic for Vietnamese legal QA.

What it does
------------
After the RAG pipeline generates an answer, CoVe acts as a self-critic:

  1. Decompose   — LLM extracts each factual claim + writes a verification question.
  2. Verify      — For each verification question, the reranker selects the most
                   relevant retrieved evidence and a second LLM call judges whether
                   that evidence supports, contradicts, or leaves the claim not proven.
  3. Revise      — A third LLM call rewrites the answer:
                     • Verified claims are left unchanged.
                     • Unverified claims are flagged with [Cần xác nhận].
                     • Contradicted claims are removed or corrected.

Why separate LLM calls?
  Decomposition, verification, and revision need different reasoning modes.
  Merging them causes the LLM to skip verification and paraphrase instead.

Cost
----
  • 1 decompose call + N × 1 verify call + 1 revise call (N ≈ 3–5 claims)
  • All calls go to the same LLM; no separate NLI model is loaded.
  • If n_unverified == 0 the revise call is skipped.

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
# Evidence utilities
# ---------------------------------------------------------------------------

def _bm25_rank_docs(query: str, docs: list[dict], k: int = 3) -> list[dict]:
    """Rank docs by BM25-style keyword overlap; fallback for _select_evidence."""
    if not docs:
        return []
    query_words = set(query.lower().split())
    if not query_words:
        return docs[:k]
    scored = sorted(
        docs,
        key=lambda d: len(query_words & set(d["page_content"].lower().split())),
        reverse=True,
    )
    return scored[:k]


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass
class Claim:
    text:           str             # verbatim claim extracted from the answer
    verification_q: str             # verification question formed by the LLM
    importance:     str   = "standard"  # "critical" | "standard" | "ancillary" (#7)
    supported:      bool  = False   # True if LLM verdict is 'supported'
    contradicted:   bool  = False   # True if LLM verdict is 'contradicted'
    evidence:       str   = ""      # best supporting chunk (truncated)
    reason:         str   = ""      # LLM explanation for the verdict (#2 / #9)

    @property
    def weight(self) -> float:
        """Importance weight for the weighted support rate (improvement #7).

        Critical claims (core legal conclusions) count 2×; ancillary claims
        (dates cited as context, illustrative examples) count 0.5×; all
        standard legal facts count 1×.
        """
        return {"critical": 2.0, "standard": 1.0, "ancillary": 0.5}.get(
            self.importance, 1.0
        )

    @property
    def status(self) -> str:
        """Three-way verdict: 'supported' | 'contradicted' | 'not_proven'.

        Derived directly from the LLM verdict flags set by _verify_claim.
        'not_proven' is the default / safe path when neither flag is set.
        """
        if self.supported:
            return "supported"
        if self.contradicted:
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
    n_supported:           int   = 0
    n_contradicted:        int   = 0
    n_not_proven:          int   = 0
    support_rate:          float = 0.0   # n_supported / n_claims  (0 if no claims)
    weighted_support_rate: float = 0.0   # importance-weighted rate: critical=2×, ancillary=0.5× (#7)
    should_abstain:        bool  = False # claim-level abstention recommendation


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
    "CRITICAL — DO NOT SPLIT ENUMERATED LISTS: When the answer lists multiple "
    "items that belong to the same legal category (e.g. company types, conditions, "
    "rights, required documents, prohibited acts), merge the ENTIRE list into ONE "
    "single claim. WRONG: creating four separate claims 'TNHH là loại hình…', "
    "'Cổ phần là loại hình…', etc. RIGHT: one claim 'Luật Doanh nghiệp 2020 quy "
    "định 4 loại hình doanh nghiệp: TNHH, cổ phần, hợp danh, doanh nghiệp tư nhân'. "
    "Each list item is NOT an independent legal fact — splitting wastes claim slots "
    "and makes verification harder. Treat the whole enumeration as one verifiable unit. "
    "CRITICAL — NEVER use demonstrative or anaphoric references such as "
    "'văn bản này', 'nghị quyết này', 'nghị quyết đó', 'điều này', 'luật trên', "
    "'quy định nêu trên', or any phrase containing 'này', 'đó', 'trên', 'nêu trên' "
    "to refer to a document or provision. These make the question unanswerable "
    "without reading the answer. ALWAYS use the EXACT name or number: e.g. write "
    "'Luật Đất đai số 31/2024/QH15 có hiệu lực từ ngày nào?' not "
    "'Luật này có hiệu lực từ ngày nào?'; write 'Nghị quyết 171/2023/QH15 quy định "
    "gì về hiệu lực?' not 'Nghị quyết này quy định gì?'. "
    "CLAIM GRANULARITY — extract LEGAL PROPOSITIONS, not arbitrary sentences. "
    "A legal proposition is one independently verifiable conclusion: which rule applies, "
    "what obligation/right/penalty is established, whether a condition is met. "
    "Peripheral supporting details (e.g. a date cited as background context, an "
    "illustrative example that does not change the legal conclusion) should be merged "
    "into the main proposition rather than extracted as separate claims. "
    "For each claim, also classify its importance as one of three levels:\n"
    "  'critical'  — a core legal conclusion that directly answers the user's question "
    "(e.g. which party bears liability, whether an act is permitted, what penalty applies, "
    "the legal status of an entity).\n"
    "  'standard'  — a supporting legal fact required to ground the conclusion "
    "(specific Điều/Khoản number, a stated condition or threshold, a defined term).\n"
    "  'ancillary' — peripheral detail that does not change the legal conclusion "
    "(effective date cited as context, an illustrative example, a minor procedural note).\n"
    "Only return JSON following the required schema."
)

_REVISE_SYSTEM = (
    "You are a Vietnamese legal expert restructuring a drafted answer.\n"
    "Task: keep ONLY verified content in the main answer body. Move all unverified "
    "content to a clearly separated footnote section at the end.\n\n"
    "Claim statuses:\n"
    "  ✅ [XÁC NHẬN]                  — supported by evidence. "
    "KEEP in the main answer body.\n"
    "  ❌ [MÂU THUẪN VỚI VĂN BẢN]    — contradicts evidence. Correct it to match the "
    "documents (or remove if uncorrectable).\n"
    "  ⚠️ [KHÔNG TÌM THẤY BẰNG CHỨNG] — not found in retrieved documents. REMOVE from "
    "the main body. Collect all such claims and list them in the ⚠️ section below.\n\n"
    "After the main answer, if there are any ⚠️ claims add EXACTLY this block:\n"
    "⚠️ [Cần xác nhận] — Chưa tìm thấy bằng chứng trong tài liệu được truy xuất cho:\n"
    "   • [claim 1]\n"
    "   • [claim 2]\n\n"
    "STRICT rules:\n"
    "- Do NOT add filler phrases like 'không có thông tin xác nhận…' or 'chưa rõ…' "
    "in the main body — the main body answers the question using ✅ content only.\n"
    "- Do NOT keep ⚠️ claims in the main body text — they belong in the footnote only.\n"
    "- Do NOT delete ✅ content or reduce its substance.\n"
    "- If an entire section of the answer has no ✅ claims, omit that section from the "
    "main body and move its key assertions to the footnote.\n"
    "- Preserve Vietnamese language and all document citations (số hiệu, Điều, Khoản).\n"
    "- Preserve markdown structure (headings, bullet points, bold) where it fits the "
    "remaining verified content."
)


_MAX_CLAIMS        = 5     # max claims to extract and check
_MAX_EVIDENCE_CHARS = 1200 # truncate evidence sent to verify/revise LLM call
                           # 800 was too tight when 3 chunks from the same doc
                           # are retrieved — the 50/30/20 budget split gives
                           # the top chunk 600 chars, enough for most Điều.
_MIN_ANSWER_LEN    = 80    # skip CoVe for very short answers

# _MIN_SUPPORT_RATE is a reporting threshold; the actual accept/hedge/abstain
# decision lives in src/agents/answer_gate.py (a graduated, cost-sensitive
# policy), not in CoVe.
_MIN_SUPPORT_RATE = 0.40

# CoVe rewrite mode: when True, an LLM pass restructures the answer so that
# only ✅ supported claims appear in the main body, and all ⚠️ not-proven /
# ❌ contradicted claims are moved to a clearly labelled footnote section.
# When False, _annotate() keeps the verbatim answer and appends the footnote
# deterministically (no risk of altering correct content, but unverified
# claims still appear in the main body).
ENABLE_REWRITE = True


def _aggregate_claims(claims: list[Claim]) -> dict:
    """Compute three-way counts, flat and importance-weighted support rates, and
    the claim-level abstention recommendation from a verified claim list.

    Weighted support rate (improvement #7): critical claims count 2×, standard 1×,
    ancillary 0.5×. This prevents a single unsupported effective-date footnote from
    dragging down an otherwise well-grounded core legal conclusion.
    """
    total = len(claims)
    if total == 0:
        return dict(
            n_supported=0, n_contradicted=0, n_not_proven=0,
            support_rate=0.0, weighted_support_rate=0.0, should_abstain=False,
        )
    n_sup = sum(c.status == "supported"    for c in claims)
    n_con = sum(c.status == "contradicted" for c in claims)
    n_np  = sum(c.status == "not_proven"   for c in claims)
    support_rate = round(n_sup / total, 3)

    # Importance-weighted rate: Claim.weight encodes critical=2, standard=1, ancillary=0.5
    w_total = sum(c.weight for c in claims)
    w_sup   = sum(c.weight for c in claims if c.status == "supported")
    weighted_support_rate = round(w_sup / w_total, 3) if w_total > 0 else 0.0

    should_abstain = (n_con > 0) or (support_rate < _MIN_SUPPORT_RATE)
    return dict(
        n_supported=n_sup, n_contradicted=n_con, n_not_proven=n_np,
        support_rate=support_rate, weighted_support_rate=weighted_support_rate,
        should_abstain=should_abstain,
    )


# ---------------------------------------------------------------------------
# Verification-question self-containment repair
# ---------------------------------------------------------------------------
# Even with prompt instructions, the LLM sometimes generates verification
# questions with deictic / anaphoric references:
#   BAD:  "Nghị quyết này có hiệu lực thi hành từ ngày nào?"
#   GOOD: "Nghị quyết 171/2023/QH15 có hiệu lực thi hành từ ngày nào?"
#
# When this happens, `_select_evidence` retrieves the wrong evidence chunks
# because the query is under-specified, and the NLI model then mis-scores the
# claim (usually to "not_proven" or spurious "contradiction").
#
# Two-part fix:
#   1. _DECOMPOSE_SYSTEM explicitly forbids this pattern with examples.
#   2. _repair_verif_q() detects and substitutes the specific entity from
#      the answer text; falls back to prepending the original question.

# Deictic references: "[instrument type] này/đó/trên" — only resolvable with
# the surrounding answer text, useless as a standalone retrieval query.
_VAGUE_DEICTIC_RE = re.compile(
    r'\b(Bộ luật|Luật|Nghị định|Thông tư(?:\s+liên\s+tịch)?|Quyết định|Nghị quyết|'
    r'Pháp lệnh|Chỉ thị|Lệnh|Sắc lệnh|Điều|Khoản|văn bản|quy định)'
    r'\s+(này|đó|trên|nêu trên)',
    re.IGNORECASE,
)

# Instrument type + explicit doc number: "Nghị quyết 171/2023/QH15"
_INST_DOCNUM_RE = re.compile(
    r'\b(Bộ luật|Luật|Nghị định|Thông tư(?:\s+liên\s+tịch)?|Quyết định|Nghị quyết|'
    r'Pháp lệnh|Chỉ thị|Lệnh|Sắc lệnh)(?:\s+số)?\s+(\d+/\d{4}/[A-ZĐ][A-ZĐ0-9\-]*)',
    re.IGNORECASE,
)

# Instrument type + proper name + 4-digit year: "Luật Đất đai 2024"
# Captures up to 8 non-newline, non-punctuation tokens before the year.
_INST_NAME_YEAR_RE = re.compile(
    r'\b(Bộ luật|Luật|Nghị định|Thông tư(?:\s+liên\s+tịch)?|Quyết định|Nghị quyết|'
    r'Pháp lệnh|Chỉ thị|Lệnh|Sắc lệnh)\s+'
    r'((?:[^\s\d,;.?!\n]+\s+){1,8}\d{4})\b',
    re.IGNORECASE,
)


def _build_ref_map(text: str) -> dict[str, str]:
    """Return {lowercase_instrument_type → full_reference} from *text*.

    Scans in order so the **last** match wins (most recent mention is the
    likeliest antecedent for a trailing demonstrative). Doc-number references
    take priority over name+year references for the same type.
    """
    refs: dict[str, str] = {}
    for m in _INST_DOCNUM_RE.finditer(text):
        refs[m.group(1).lower()] = m.group(0)
    for m in _INST_NAME_YEAR_RE.finditer(text):
        key = m.group(1).lower()
        if key not in refs:          # doc-number already found → keep it
            refs[key] = m.group(0)
    return refs


def _repair_verif_q(
    verif_q: str,
    claim_text: str,
    answer_text: str,
    original_question: str,
) -> str:
    """Replace deictic instrument references with specific names.

    Looks for the antecedent in *answer_text* (primary) and *claim_text*
    (secondary), substitutes it, and logs a warning so the repair is visible.
    Falls back to prepending the original question when nothing resolves.
    """
    if not _VAGUE_DEICTIC_RE.search(verif_q):
        return verif_q  # already self-contained — fast path

    ref_map = _build_ref_map(f"{answer_text}\n{claim_text}")

    def _sub(m: re.Match) -> str:
        key = m.group(1).lower()
        # Direct type match
        if key in ref_map:
            return ref_map[key]
        # Prefix / substring match (handles "luật" ↔ "bộ luật")
        for stored_key, full_ref in ref_map.items():
            if key in stored_key or stored_key in key:
                return full_ref
        return m.group(0)   # unresolved — leave unchanged

    repaired = _VAGUE_DEICTIC_RE.sub(_sub, verif_q)

    if repaired == verif_q:
        # Entity not found in either text — prepend original question so the
        # retrieval query at least has the right topic.
        repaired = f"[Ngữ cảnh: {original_question}] {verif_q}"
        print("[cove] verif_q deictic unresolved, added context prefix: "
              + repr(verif_q[:60]).encode("ascii", "replace").decode())
    else:
        print("[cove] verif_q repaired: "
              + repr(verif_q[:60]).encode("ascii", "replace").decode()
              + " -> "
              + repr(repaired[:60]).encode("ascii", "replace").decode())

    return repaired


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
            verification_q: str = Field(..., description="Câu hỏi xác minh tự chứa đủ thông tin")
            importance:     str = Field(
                "standard",
                description="'critical' | 'standard' | 'ancillary' — mức độ quan trọng của khẳng định"
            )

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

        _VALID_IMP = {"critical", "standard", "ancillary"}
        return [
            Claim(
                text           = c.text,
                verification_q = _repair_verif_q(
                    c.verification_q, c.text, answer, question,
                ),
                importance     = c.importance if c.importance in _VALID_IMP else "standard",
            )
            for c in result.claims[:_MAX_CLAIMS]
        ]

    except Exception as exc:
        print(f"[cove] decompose failed: {exc}")
        return []


# ---------------------------------------------------------------------------
# Step 2: verify each claim via reranked evidence + LLM judgment
# ---------------------------------------------------------------------------

def _select_evidence(query: str, docs: list[dict], k: int = 3) -> list[dict]:
    """Pick the k documents most relevant to `query` for use as the verification premise.

    Uses the CrossEncoder reranker (query–document relevance) rather than BM25
    bag-of-words overlap — whitespace BM25 is weak on Vietnamese and often misses
    the chunk that actually contains the claim's source article. Falls back to
    BM25 if the reranker is unavailable, so verification never crashes.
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
        return _bm25_rank_docs(query, docs, k=k)


def _verify_claim(claim: Claim, docs: list[dict], question: str = "") -> Claim:
    """Check one claim against retrieved evidence using LLM judgment.

    Three improvements over the baseline single-word verifier:

    #3 — Question context: the original user question is included in the
         verification prompt so the LLM can resolve contextual contradictions
         (e.g. "doanh nghiệp tư nhân có tư cách pháp nhân không?" makes the
         contradiction obvious only when the question is visible).

    #4 — Hybrid evidence query: evidence retrieval uses
         `question + claim.text + verification_q` instead of verification_q
         alone, reducing the cascade where a single decomposition error
         contaminates both retrieval and the subsequent verdict.

    #2 + #9 — Structured verdict + reason: the LLM returns
         {"verdict": "…", "reason": "…"} instead of a single word. The
         chain-of-thought required to produce a Vietnamese citation snippet
         dramatically improves verdict consistency and makes every decision
         auditable. The `reason` is stored on the claim for the XAI panel.

    Fails CLOSED: any exception leaves both flags False → status = 'not_proven'
    (the safe path for legal QA; a false 'supported' is worse than a false flag).
    """
    try:
        # #4: Hybrid evidence query — combines all context signals so a single
        # decomposition error does not corrupt the entire retrieval chain.
        hybrid_q = " ".join(filter(None, [question, claim.text, claim.verification_q]))
        top_docs = _select_evidence(hybrid_q, docs, k=3)

        # Weight the highest-ranked doc more heavily (50 / 30 / 20 split).
        # Equal budgets dilute the most relevant chunk and risk cutting off
        # enumerated lists that appear mid-sentence in Điều 1-style articles.
        _BUDGETS = [
            int(_MAX_EVIDENCE_CHARS * 0.50),
            int(_MAX_EVIDENCE_CHARS * 0.30),
            int(_MAX_EVIDENCE_CHARS * 0.20),
        ]
        evidence = " ".join(
            d["page_content"][:_BUDGETS[i]] for i, d in enumerate(top_docs)
        )
        claim.evidence = evidence[:_MAX_EVIDENCE_CHARS]

        from src.llm import get_llm
        from pydantic import BaseModel as _PBM, Field as _PF

        # #2 + #9: structured output forces chain-of-thought before the label.
        class _VerdictResult(_PBM):
            verdict: str = _PF(
                ...,
                description="Exactly one of: supported, contradicted, not_proven",
            )
            reason: str = _PF(
                ...,
                description=(
                    "Giải thích ngắn bằng tiếng Việt (≤120 ký tự) "
                    "trích dẫn đoạn bằng chứng ủng hộ phán quyết"
                ),
            )

        llm    = get_llm().with_structured_output(_VerdictResult)
        result = llm.invoke([
            {"role": "system", "content": (
                "Bạn là chuyên gia pháp lý Việt Nam. "
                "Dựa vào bằng chứng được cung cấp, hãy phân loại khẳng định sau "
                "thành đúng một trong ba loại:\n"
                "  supported    — bằng chứng ủng hộ khẳng định, kể cả gián tiếp. "
                "Lưu ý: nếu khẳng định đề cập một mục trong danh sách liệt kê và "
                "bằng chứng liệt kê danh sách đó (dù không đầy đủ), hãy phân loại "
                "là 'supported'.\n"
                "  contradicted — bằng chứng trực tiếp mâu thuẫn với khẳng định, "
                "HOẶC có mâu thuẫn thời gian rõ ràng (ví dụ: khẳng định rằng một Nghị "
                "định/Thông tư ban hành năm 20XX đã sửa đổi một Luật được ban hành năm "
                "20YY trong đó XX < YY là không thể vì văn bản sửa đổi không thể ra đời "
                "trước văn bản được sửa đổi).\n"
                "  not_proven   — bằng chứng không đề cập đến khẳng định này\n"
                "Trả về JSON với hai trường: 'verdict' (một trong ba nhãn) và "
                "'reason' (trích dẫn ≤120 ký tự bằng tiếng Việt giải thích phán quyết)."
            )},
            # #3: include original question so contextual contradictions are visible
            {"role": "user", "content": (
                (f"Câu hỏi gốc: {question}\n\n" if question else "") +
                f"Bằng chứng:\n{evidence}\n\n"
                f"Khẳng định: {claim.text}\n\n"
                f"Phân loại:"
            )},
        ])

        raw = (result.verdict or "").strip().lower().split()[0]
        if raw.startswith("support"):
            verdict = "supported"
        elif raw.startswith("contradict"):
            verdict = "contradicted"
        else:
            verdict = "not_proven"

        claim.supported    = (verdict == "supported")
        claim.contradicted = (verdict == "contradicted")
        claim.reason       = (result.reason or "")[:120]

    except Exception as exc:
        print(f"[cove] verify_claim failed for '{claim.text[:40]}…': {exc}")
        claim.supported    = False
        claim.contradicted = False

    return claim


# ---------------------------------------------------------------------------
# Step 3: annotate (default) — or legacy LLM revise (behind ENABLE_REWRITE)
# ---------------------------------------------------------------------------

def _annotate(answer: str, claims: list[Claim]) -> str:
    """Deterministically append a CoVe verification note to the answer.

    Verification is advisory: it LABELS each claim (supported / not_proven /
    contradicted) but never rewrites the answer (which risks turning a correct
    answer into a defensive non-answer). Instead we keep the original answer
    verbatim and list the claims NOT grounded in the retrieved documents —
    surfaced for the reader, not silently presented as fact.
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
    """Restructure the answer so that only ✅ supported claims appear in the main
    body. All ⚠️ not-proven and ❌ contradicted claims are moved to an explicit
    footnote section at the end of the response.

    Returns the original string unchanged on any exception (caller detects this
    and falls back to _annotate()).
    """
    try:
        from src.llm import get_llm

        # Three-way summary driven by Claim.status (LLM judgment),
        # passed verbatim to _REVISE_SYSTEM as the restructuring instruction.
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

    # Step 2 — verify each claim (LLM judgment, no extra retrieval)
    # Pass the original question so contextual contradictions are visible (#3).
    claims = [_verify_claim(c, docs, question=question) for c in claims]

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

    # Step 3 — restructure the answer so only ✅ supported claims remain in the
    # main body; all ⚠️ / ❌ claims move to a labelled footnote.
    # Falls back to deterministic _annotate() when ENABLE_REWRITE is off or the
    # LLM rewrite call fails (revise() already returns original on exception).
    if ENABLE_REWRITE:
        verified = _revise(answer, question, claims, docs)
        # If revise returned unmodified text (LLM call failed), still annotate
        if verified.strip() == answer.strip():
            verified = _annotate(answer, claims)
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
