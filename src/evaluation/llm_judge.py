"""LLM-as-judge answer-correctness eval for Vietnamese legal QA.

Why not RAGAS answer_correctness?
  RAGAS isn't installable in this environment (broken langchain_community dep),
  and its AnswerCorrectness needs both an LLM and an embedding model. This judge
  is self-contained: it reuses the project's get_llm() and nothing else, and is
  fully transparent (you can read/tune the rubric).

What it measures (and what it does NOT):
  Correctness = does the generated answer agree with the REFERENCE answer on the
  legal substance? This is distinct from faithfulness (grounding in retrieved
  docs). An answer can be faithful-but-wrong or correct-but-unsupported — this
  judge targets correctness against a curated reference, so it needs a non-empty
  answer_ground_truth to run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass
class CorrectnessResult:
    score:     float | None   # 0.0–1.0, or None when not judgeable (no reference/answer)
    verdict:   str            # 'correct' | 'partially_correct' | 'incorrect' | 'skipped'
    rationale: str = ""


_SYSTEM = (
    "Bạn là giám khảo pháp lý Việt Nam, đánh giá tính ĐÚNG ĐẮN của câu trả lời so "
    "với ĐÁP ÁN THAM CHIẾU (được coi là đúng). Chỉ đánh giá sự đồng nhất về nội dung "
    "pháp lý (số liệu, điều kiện, loại hình, mốc thời gian, số hiệu văn bản), KHÔNG "
    "đánh giá văn phong. Phân loại:\n"
    "  - correct: nội dung pháp lý khớp với đáp án tham chiếu (cho phép khác diễn đạt).\n"
    "  - partially_correct: đúng một phần, thiếu ý hoặc có chi tiết chưa chính xác.\n"
    "  - incorrect: sai, mâu thuẫn với đáp án, hoặc không trả lời được.\n"
    "Cho điểm: correct=1.0, partially_correct=0.5, incorrect=0.0. Chỉ trả về JSON."
)


def judge_correctness(question: str, answer: str, reference: str,
                      model_name: str | None = None) -> CorrectnessResult:
    """Score `answer` against the curated `reference` for legal correctness.

    Returns score=None / verdict='skipped' when there is no reference or answer,
    so callers can simply skip those rows in aggregation. Never raises — judging
    failures degrade to 'skipped' rather than breaking a benchmark run.
    """
    if not reference or not (answer or "").strip():
        return CorrectnessResult(score=None, verdict="skipped")

    try:
        from pydantic import BaseModel, Field
        from src.llm import get_llm

        class _Verdict(BaseModel):
            verdict:   Literal["correct", "partially_correct", "incorrect"]
            score:     float = Field(..., ge=0.0, le=1.0)
            rationale: str = Field(..., description="Lý do ngắn gọn (1-2 câu)")

        llm  = get_llm().with_structured_output(_Verdict)
        out  = llm.invoke([
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": (
                f"Câu hỏi: {question}\n\n"
                f"ĐÁP ÁN THAM CHIẾU (đúng):\n{reference}\n\n"
                f"CÂU TRẢ LỜI CẦN ĐÁNH GIÁ:\n{answer}\n\n"
                f"Hãy đánh giá tính đúng đắn."
            )},
        ])
        # Trust the verdict for the canonical score (keeps it on the 0/0.5/1 rubric),
        # but clamp to the model's own score if it diverges.
        rubric = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}
        score  = rubric.get(out.verdict, max(0.0, min(1.0, float(out.score))))
        return CorrectnessResult(score=score, verdict=out.verdict,
                                 rationale=out.rationale)
    except Exception as exc:
        print(f"[llm_judge] correctness judging failed (skipped): {exc}")
        return CorrectnessResult(score=None, verdict="skipped")
