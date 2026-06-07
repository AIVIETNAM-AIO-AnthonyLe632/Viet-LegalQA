"""Unit tests for query decomposition gating + merging (no LLM / store needed).

Run with:  pytest tests/test_decompose.py      (or)   python tests/test_decompose.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from types import SimpleNamespace

from langchain_core.documents import Document
from src.retrieval.decompose import is_compound, _merge_round_robin, _doc_key


# ── is_compound: should NOT trigger on atomic queries ───────────────────────

def test_atomic_short_with_va():
    # "và" present but the query is short (a single info need) → atomic
    assert is_compound("Quyền và nghĩa vụ của các bên trong hợp đồng?") is False

def test_atomic_temporal_single():
    # a temporal phrase ("từ ngày") is not a conjunction → atomic
    assert is_compound("Luật Đất đai 2024 có hiệu lực từ ngày nào?") is False

def test_atomic_plain_factual():
    assert is_compound("Thời hiệu khởi kiện vụ án dân sự là bao lâu?") is False


# ── is_compound: SHOULD trigger on genuine multi-need queries ───────────────

def test_compound_long_conjunction():
    q = ("Nhà đầu tư nước ngoài có được thành lập công ty logistics không "
         "và cần những giấy phép gì để hoạt động hợp pháp?")
    assert is_compound(q) is True

def test_compound_two_questions():
    assert is_compound("Thuế suất thuế GTGT là bao nhiêu? Khi nào phải nộp tờ khai?") is True

def test_compound_citation_bound():
    q = ("Theo Nghị định 100/2019/NĐ-CP, mức phạt vi phạm nồng độ cồn là bao nhiêu "
         "và người vi phạm có bị tước giấy phép lái xe không?")
    assert is_compound(q) is True

def test_compound_multi_entity_analysis():
    analysis = SimpleNamespace(entities=["thuế GTGT", "hóa đơn điện tử", "khấu trừ"])
    q = "Quy định về thuế GTGT, hóa đơn điện tử và điều kiện khấu trừ áp dụng thế nào?"
    assert is_compound(q, analysis) is True


# ── merge + dedup ───────────────────────────────────────────────────────────

def _d(doc_id, ci=0, text=None):
    return Document(page_content=text or f"content-{doc_id}",
                    metadata={"doc_id": doc_id, "chunk_index": ci})

def test_round_robin_interleaves_and_dedups():
    subA = [_d("1"), _d("2"), _d("3")]
    subB = [_d("2"), _d("4"), _d("5")]       # "2" duplicates across subs
    merged = _merge_round_robin([subA, subB], k=4)
    assert [d.metadata["doc_id"] for d in merged] == ["1", "2", "4", "3"]

def test_round_robin_respects_k():
    subA = [_d(str(i)) for i in range(10)]
    assert len(_merge_round_robin([subA], k=3)) == 3

def test_doc_key_missing_metadata_uses_content_hash():
    # two docs with NO doc_id but different content must NOT collapse together
    a = Document(page_content="alpha", metadata={})
    b = Document(page_content="beta",  metadata={})
    assert _doc_key(a) != _doc_key(b)
    merged = _merge_round_robin([[a, b]], k=5)
    assert len(merged) == 2   # both kept, not collapsed into "_0"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = 0
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
        passed += 1
    print(f"\n{passed}/{len(fns)} decomposition tests passed")
