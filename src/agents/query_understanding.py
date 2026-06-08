"""Query Understanding & Rewriting for Vietnamese legal questions.

Hybrid design:
  - Deterministic regex extracts citations and temporal expressions (auditable,
    free, fast — important for legal traceability).
  - One structured LLM call classifies intent, extracts legal entities, and
    rewrites the query for retrieval.

Public API
----------
    analyze_query(question, use_llm=True) -> QueryAnalysis

The returned QueryAnalysis flows into the retrieval router (intent), metadata
filtering (temporal), and the downstream Citation Validator (citations).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Literal

Intent = Literal["factual", "multi_hop", "temporal", "reasoning"]

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass
class QueryAnalysis:
    original_query: str
    cleaned_query: str
    intent: Intent
    entities: list[str] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    temporal: dict | None = None
    rewritten_query: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# 1. Cleaning
# ---------------------------------------------------------------------------

def _clean(text: str) -> str:
    """Normalise whitespace and strip control noise (keeps Vietnamese diacritics)."""
    text = text.replace(" ", " ")          # non-breaking space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 2. Deterministic regex extraction (citations + temporal)
# ---------------------------------------------------------------------------

# Structural references: Điều 5, Khoản 2, Điểm a, Điều 12a
_RE_STRUCTURAL = re.compile(
    r"\b(Điều|Khoản|Điểm|Chương|Mục)\s+(\d+[a-zđ]?|[a-zđ])\b",
    re.IGNORECASE,
)
# Document numbers: 100/2019/NĐ-CP, 01/2020/TT-BCA, 52/2014/QH13
_RE_DOC_NUMBER = re.compile(r"\b\d+/\d{4}/[A-ZĐ][A-ZĐ0-9\-]*\b")
# Document type + year: Luật ... 2020, Nghị định ... 2019
_RE_DOC_TYPE_YEAR = re.compile(
    r"\b(Bộ luật|Luật|Pháp lệnh|Nghị định|Thông tư(?: liên tịch)?|"
    r"Quyết định|Nghị quyết|Chỉ thị|Sắc lệnh|Lệnh)\b"
    r"(?:[^,.;:?\n]{0,60}?\b(\d{4})\b)?",
    re.IGNORECASE,
)

# Temporal
_RE_FULL_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_RE_YEAR      = re.compile(r"\b(19|20)\d{2}\b")

_TEMPORAL_CONSTRAINTS = [
    ("effective", ["còn hiệu lực", "có hiệu lực", "đang áp dụng", "hiện hành"]),
    ("expired",   ["hết hiệu lực", "đã bãi bỏ", "không còn hiệu lực", "đã thay thế"]),
    ("after",     ["sau năm", "sau ngày", "kể từ năm"]),
    ("before",    ["trước năm", "trước ngày"]),
    ("from",      ["từ ngày", "kể từ ngày", "có hiệu lực từ"]),
]


def _extract_citations(text: str) -> list[str]:
    found: list[str] = []
    for m in _RE_STRUCTURAL.finditer(text):
        found.append(f"{m.group(1).title()} {m.group(2)}")
    found.extend(_RE_DOC_NUMBER.findall(text))
    for m in _RE_DOC_TYPE_YEAR.finditer(text):
        doc_type, year = m.group(1), m.group(2)
        found.append(f"{doc_type} {year}".strip() if year else doc_type)
    # Deduplicate, preserve order
    seen, out = set(), []
    for c in found:
        key = c.lower()
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _extract_temporal(text: str) -> dict | None:
    low = text.lower()
    years = sorted({int(m.group(0)) for m in _RE_YEAR.finditer(text)})
    dates = [f"{d}/{mo}/{y}" for d, mo, y in _RE_FULL_DATE.findall(text)]

    constraint = None
    for label, kws in _TEMPORAL_CONSTRAINTS:
        if any(kw in low for kw in kws):
            constraint = label
            break

    if not years and not dates and constraint is None:
        return None
    return {"years": years, "dates": dates, "constraint": constraint}


# ---------------------------------------------------------------------------
# 3. Rule-based intent fallback (used when LLM disabled or fails)
# ---------------------------------------------------------------------------

_MULTI_HOP_KWS = ["sửa đổi", "thay thế", "bãi bỏ", "tham chiếu", "dẫn chiếu", "căn cứ", "liên quan"]
_TEMPORAL_KWS  = ["còn hiệu lực", "hết hiệu lực", "sau năm", "trước năm", "từ ngày", "có hiệu lực"]
_REASONING_KWS = ["tại sao", "vì sao", "có được", "có phải", "có bị", "trường hợp", "nếu"]


def _rule_intent(text: str, temporal: dict | None) -> Intent:
    low = text.lower()
    if any(kw in low for kw in _MULTI_HOP_KWS):
        return "multi_hop"
    if temporal is not None or any(kw in low for kw in _TEMPORAL_KWS):
        return "temporal"
    if any(kw in low for kw in _REASONING_KWS):
        return "reasoning"
    return "factual"


# ---------------------------------------------------------------------------
# 4. LLM structured extraction (intent + entities + rewrite)
# ---------------------------------------------------------------------------

_LLM_SYSTEM = (
    "You are a Vietnamese legal question analysis assistant."
    "Task: Classify intent, extract legal entities, and rewrite the question"
    "for better document retrieval. Return only schema-based data."
)

_LLM_INTENT_GUIDE = (
    "Classify intents into ONE of the following:\n"
    "- factual: asks for a specific rule/definition.\n"
    "- multi-hop: requires linking multiple documents (sửa đổi, thay thế, dẫn chiếu, căn cứ).\n"
    "- temporal: depends on the time/validity (năm, ngày, còn/hết hiệu lực).\n"
    "- reasoning: requires inferring conditions/assumptions (nếu, trường hợp, có được...).\n"
)


def _llm_extract(cleaned: str, citations: list[str], temporal: dict | None) -> dict | None:
    """Return {'intent','entities','rewritten_query'} or None on failure."""
    try:
        from pydantic import BaseModel, Field
        from src.llm import get_llm

        class _Fields(BaseModel):
            intent: Intent = Field(..., description="Một trong: factual, multi_hop, temporal, reasoning")
            entities: list[str] = Field(default_factory=list,
                                        description="Thực thể pháp lý: tên luật, cơ quan, thuật ngữ")
            rewritten_query: str = Field(..., description="Câu hỏi viết lại, rõ ràng, đầy đủ để truy xuất")

        hint = ""
        if citations:
            hint += f"\nTrích dẫn phát hiện (regex): {', '.join(citations)}"
        if temporal:
            hint += f"\nThông tin thời gian (regex): {temporal}"

        llm = get_llm().with_structured_output(_Fields)
        result: _Fields = llm.invoke([
            {"role": "system", "content": _LLM_SYSTEM},
            {"role": "user", "content":
                f"{_LLM_INTENT_GUIDE}\nCâu hỏi: {cleaned}{hint}"},
        ])
        return {
            "intent": result.intent,
            "entities": result.entities,
            "rewritten_query": result.rewritten_query.strip() or cleaned,
        }
    except Exception as exc:  # network down, key invalid, parse error
        print(f"[query_understanding] LLM extraction failed, using rules: {exc}")
        return None


# ---------------------------------------------------------------------------
# 5. Public entry point
# ---------------------------------------------------------------------------

def analyze_query(question: str, use_llm: bool = True) -> QueryAnalysis:
    """Analyse a Vietnamese legal question into a structured QueryAnalysis."""
    cleaned    = _clean(question)
    citations  = _extract_citations(cleaned)
    temporal   = _extract_temporal(cleaned)

    llm_out = _llm_extract(cleaned, citations, temporal) if use_llm else None

    if llm_out is not None:
        intent    = llm_out["intent"]
        entities  = llm_out["entities"]
        rewritten = llm_out["rewritten_query"]
    else:
        intent    = _rule_intent(cleaned, temporal)
        entities  = []
        rewritten = cleaned

    return QueryAnalysis(
        original_query=question,
        cleaned_query=cleaned,
        intent=intent,
        entities=entities,
        citations=citations,
        temporal=temporal,
        rewritten_query=rewritten,
    )


if __name__ == "__main__":
    import sys, json
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

    tests = [
        "Luật Đất đai 2024 có hiệu lực từ ngày nào?",
        "Nghị định nào đã sửa đổi Điều 5 của Luật Doanh nghiệp 2020?",
        "Điều kiện để được cấp Giấy chứng nhận quyền sử dụng đất là gì?",
        "Quy định tại Khoản 2 Điều 12 Nghị định 100/2019/NĐ-CP còn hiệu lực không?",
    ]
    for q in tests:
        a = analyze_query(q, use_llm=False)   # rule-only for offline test
        print(json.dumps(a.to_dict(), ensure_ascii=False, indent=2))
        print("─" * 60)
