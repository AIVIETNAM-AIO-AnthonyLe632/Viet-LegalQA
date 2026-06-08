"""Scope/authority-aware reranking: a special-population doc is demoted for a
general query, but NOT when the query is about that population; general national
authority gets a mild boost. Pure-function, runs offline."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from types import SimpleNamespace
from src.retrieval.filters import scope_authority_score, scope_authority_reorder

_POLICE = {"title": "Hướng dẫn BHXH bắt buộc đối với sĩ quan, hạ sĩ quan Công an nhân dân",
           "authority": "Bộ Công an"}
_GENERAL = {"title": "Quy định chi tiết và hướng dẫn Luật Bảo hiểm xã hội",
            "authority": "Chính phủ"}

GENERAL_Q = "Đi tù có được hưởng bảo hiểm không?"
POLICE_Q  = "Chiến sĩ công an đi tù có được hưởng bảo hiểm không?"


def test_special_pop_penalised_for_general_query():
    assert scope_authority_score(GENERAL_Q, _POLICE) < 0

def test_special_pop_not_penalised_when_query_is_about_it():
    # query mentions công an → no scope penalty
    assert scope_authority_score(POLICE_Q, _POLICE) >= 0

def test_general_authority_gets_bonus():
    assert scope_authority_score(GENERAL_Q, _GENERAL) > 0

def test_reorder_promotes_general_over_special_for_general_query():
    # police doc has HIGHER raw rerank_score, but scope reorder should lift the
    # general doc above it for a general question.
    police  = SimpleNamespace(metadata={**_POLICE,  "rerank_score": 1.0})
    general = SimpleNamespace(metadata={**_GENERAL, "rerank_score": 0.5})
    out = scope_authority_reorder(GENERAL_Q, [police, general])
    assert out[0].metadata["authority"] == "Chính phủ"   # general now first

def test_reorder_keeps_clearly_more_relevant_doc():
    # if the police doc is MUCH more relevant, the small scope penalty shouldn't flip it
    police  = SimpleNamespace(metadata={**_POLICE,  "rerank_score": 5.0})
    general = SimpleNamespace(metadata={**_GENERAL, "rerank_score": 0.5})
    out = scope_authority_reorder(GENERAL_Q, [general, police])
    assert "Công an" in out[0].metadata["title"]         # police stays first


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} scope-rerank tests passed")
