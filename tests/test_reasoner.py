"""Reasoner routing: atomic questions → fast single-shot; compound questions →
structured grounded reasoning. Stubs the LLM/decompose so it runs offline."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import src.agents.reasoner as R

_DOCS = [{"page_content": "Điều 117 ...", "metadata": {"doc_id": "95942", "title": "Dân sự"}}]


def _patch(single_shot_ret="SINGLE", reason_ret="REASONED", subs=None):
    saved = (R._single_shot, R.decompose_query if hasattr(R, "decompose_query") else None)
    calls = {"single": 0, "reason": 0}
    R._single_shot = lambda q, d: (calls.__setitem__("single", calls["single"] + 1) or single_shot_ret)
    # stub the LLM used in the reasoning branch
    import src.llm as llm_mod
    saved_llm = llm_mod.get_llm
    class _Resp:  # minimal .content holder
        def __init__(self, c): self.content = c
    class _LLM:
        def invoke(self, msgs):
            calls["reason"] += 1
            return _Resp(reason_ret)
    llm_mod.get_llm = lambda: _LLM()
    # stub decompose used inside reasoner
    import src.retrieval.decompose as dec
    saved_dec = dec.decompose_query
    dec.decompose_query = lambda q, max_sub=3: (subs if subs is not None else [q])
    return calls, (saved, saved_llm, saved_dec)


def _restore(state):
    (saved, saved_llm, saved_dec) = state
    R._single_shot = saved[0]
    import src.llm as llm_mod;            llm_mod.get_llm = saved_llm
    import src.retrieval.decompose as dec; dec.decompose_query = saved_dec


def test_atomic_question_uses_single_shot():
    calls, st = _patch()
    try:
        out = R.reason_and_answer("Thời hiệu khởi kiện dân sự là bao lâu?", _DOCS)
        assert out == "SINGLE" and calls["single"] == 1 and calls["reason"] == 0
    finally:
        _restore(st)

def test_compound_question_uses_reasoner():
    q = ("Giao dịch 2015 có hợp lệ không và khi thu hồi đất ai được bồi thường "
         "và việc xây nhà ảnh hưởng thế nào đến mức bồi thường?")
    calls, st = _patch(subs=["a?", "b?", "c?"])
    try:
        out = R.reason_and_answer(q, _DOCS)
        assert out == "REASONED" and calls["reason"] == 1
    finally:
        _restore(st)

def test_reasoner_disabled_falls_back():
    calls, st = _patch()
    saved_flag = R.ENABLE_REASONER
    R.ENABLE_REASONER = False
    try:
        out = R.reason_and_answer("anything compound and long and với và và và?", _DOCS)
        assert out == "SINGLE"
    finally:
        R.ENABLE_REASONER = saved_flag
        _restore(st)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} reasoner tests passed")
