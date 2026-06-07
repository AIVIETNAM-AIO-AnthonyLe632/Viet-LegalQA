"""Unit tests for the query router (heuristic mode — no trained model needed).

Run with:  pytest tests/test_router.py   (or)   python tests/test_router.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from types import SimpleNamespace
from src.retrieval.router import (
    extract_features, features_vector, heuristic_route, route,
    FEATURE_NAMES, STRATEGIES,
)


def _analysis(citations=None, entities=None, temporal=None):
    return SimpleNamespace(citations=citations or [], entities=entities or [],
                           temporal=temporal)


def test_features_keys_and_vector_length():
    f = extract_features("Luật Doanh nghiệp 2020 quy định gì?", _analysis())
    assert set(f) == set(FEATURE_NAMES)
    assert len(features_vector(f)) == len(FEATURE_NAMES)

def test_features_detect_doctype_and_doc_number():
    f = extract_features("Theo Nghị định 100/2019/NĐ-CP, mức phạt là bao nhiêu?",
                         _analysis(citations=["100/2019/NĐ-CP"]))
    assert f["has_doctype"] == 1.0
    assert f["n_doc_numbers"] == 1.0

def test_route_amendment_to_ppr():
    f = extract_features("Nghị định nào sửa đổi, bổ sung Nghị định 43/2014/NĐ-CP?",
                         _analysis(citations=["43/2014/NĐ-CP"]))
    assert heuristic_route(f) == "ppr"

def test_route_compound_to_agentic():
    q = ("Nhà đầu tư nước ngoài có được thành lập công ty logistics không "
         "và cần những giấy phép gì để hoạt động hợp pháp?")
    assert heuristic_route(extract_features(q, _analysis())) == "agentic"

def test_route_temporal_to_hybrid():
    f = extract_features("Quy định bảo hiểm xã hội nào còn hiệu lực sau năm 2023?",
                         _analysis(temporal={"constraint": "effective", "years": [2023]}))
    assert heuristic_route(f) == "hybrid"

def test_route_short_factual_to_reranker():
    f = extract_features("Thời hiệu khởi kiện dân sự là bao lâu?", _analysis())
    assert heuristic_route(f) == "reranker"

def test_route_always_valid_strategy():
    for q in ["", "abc", "Luật gì?", "A và B và C và D và E và F và G và H?"]:
        assert route(q, _analysis()) in STRATEGIES


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} router tests passed")
