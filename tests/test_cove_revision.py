"""CoVe is annotate-only by default: NLI labels claims (advisory/XAI) and CoVe
deterministically appends a verification note listing ungrounded claims — it
never invokes the LLM rewrite unless ENABLE_REWRITE is turned on. Runs offline
by stubbing the LLM/NLI steps."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import src.agents.cove as cove
from src.agents.cove import Claim, chain_of_verification


def _claim(e, n, c, text="x"):
    cl = Claim(text=text, verification_q="q", entailment=e, neutral=n, contradiction=c)
    cl.supported = (e >= n and e >= c)
    return cl


def _run_with(claims, enable_rewrite=False):
    saved_d, saved_v, saved_r = cove._decompose, cove._verify_claim, cove._revise
    saved_flag = cove.ENABLE_REWRITE
    flags = {"revise_called": False}
    cove._decompose    = lambda a, d, question="": claims
    cove._verify_claim = lambda c, d: c
    def _fake_revise(*a, **k):
        flags["revise_called"] = True
        return "LLM REWRITTEN"
    cove._revise = _fake_revise
    cove.ENABLE_REWRITE = enable_rewrite
    try:
        ans = "x" * 100
        res = chain_of_verification(ans, "q?", [{"page_content": "doc", "metadata": {}}])
        return res, flags, ans
    finally:
        cove._decompose, cove._verify_claim, cove._revise = saved_d, saved_v, saved_r
        cove.ENABLE_REWRITE = saved_flag


def test_all_supported_no_annotation():
    claims = [_claim(0.9, 0.05, 0.05), _claim(0.8, 0.1, 0.1)]
    res, flags, ans = _run_with(claims)
    assert res.revision_made is False
    assert res.verified_answer == ans
    assert flags["revise_called"] is False

def test_not_proven_annotated_no_llm_rewrite():
    claims = [_claim(0.07, 0.86, 0.07, text="Khẳng định A"), _claim(0.9, 0.05, 0.05)]
    res, flags, ans = _run_with(claims)
    assert flags["revise_called"] is False          # NLI advisory — no LLM rewrite
    assert res.verified_answer.startswith(ans)        # original kept verbatim
    assert "Cần xác nhận" in res.verified_answer      # ungrounded claim surfaced
    assert "Khẳng định A" in res.verified_answer

def test_contradiction_annotated_by_default():
    claims = [_claim(0.1, 0.2, 0.7, text="Khẳng định sai"), _claim(0.9, 0.05, 0.05)]
    res, flags, ans = _run_with(claims, enable_rewrite=False)
    assert flags["revise_called"] is False            # default: annotate, not rewrite
    assert "mâu thuẫn" in res.verified_answer.lower()
    assert "Khẳng định sai" in res.verified_answer

def test_llm_rewrite_only_when_enabled_and_contradiction():
    claims = [_claim(0.1, 0.2, 0.7), _claim(0.9, 0.05, 0.05)]
    res, flags, _ = _run_with(claims, enable_rewrite=True)
    assert flags["revise_called"] is True
    assert res.verified_answer == "LLM REWRITTEN"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} cove-annotation tests passed")
