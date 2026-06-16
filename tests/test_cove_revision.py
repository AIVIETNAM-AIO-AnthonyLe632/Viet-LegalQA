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


# ---------------------------------------------------------------------------
# Verification-question repair (_repair_verif_q) — all pure Python, no deps
# ---------------------------------------------------------------------------

from src.agents.cove import _repair_verif_q

_QUESTION = "Luật Đất đai 2024 có hiệu lực từ ngày nào?"

def test_repair_doc_number_substitution():
    """'Nghị quyết này' → 'Nghị quyết 171/2023/QH15' when answer names it."""
    answer = ("Theo Nghị quyết 171/2023/QH15 của Quốc hội, "
              "Luật Đất đai 2024 có hiệu lực từ ngày 01/01/2025.")
    vq = "Nghị quyết này có hiệu lực thi hành từ ngày nào?"
    repaired = _repair_verif_q(vq, "claim text", answer, _QUESTION)
    assert "171/2023/QH15" in repaired, repaired
    assert "này" not in repaired, repaired

def test_repair_law_name_year_substitution():
    """'Luật này' → 'Luật Đất đai 2024' when answer names it."""
    answer = "Luật Đất đai 2024 (Luật số 31/2024/QH15) quy định như sau..."
    vq = "Luật này có hiệu lực từ ngày nào?"
    repaired = _repair_verif_q(vq, "", answer, _QUESTION)
    # Should contain the doc number (doc number takes priority over name+year)
    assert "31/2024/QH15" in repaired or "Đất đai" in repaired, repaired
    assert "Luật này" not in repaired, repaired

def test_repair_noop_when_already_specific():
    """A question without demonstratives is returned unchanged."""
    vq = "Nghị quyết 171/2023/QH15 có hiệu lực thi hành từ ngày nào?"
    assert _repair_verif_q(vq, "", "", _QUESTION) == vq

def test_repair_context_prefix_fallback():
    """When no antecedent found, original question is prepended as context."""
    vq = "Nghị quyết này có hiệu lực từ ngày nào?"
    repaired = _repair_verif_q(vq, "", "", _QUESTION)
    assert _QUESTION in repaired, repaired
    # Fallback still contains the original question fragment
    assert "Nghị quyết" in repaired, repaired

def test_repair_claim_text_used_as_secondary():
    """Entity in claim_text (not answer_text) is still resolved."""
    claim = "Nghị quyết 171/2023/QH15 quy định ngày hiệu lực."
    vq = "Nghị quyết này quy định gì về ngày hiệu lực?"
    repaired = _repair_verif_q(vq, claim, "", _QUESTION)
    assert "171/2023/QH15" in repaired, repaired

def test_repair_multiple_deictics_in_one_question():
    """All occurrences of vague references are repaired, not just the first."""
    answer = ("Nghị định 10/2023/NĐ-CP và Thông tư 02/2023/TT-BTC "
              "quy định về điều kiện.")
    vq = "Nghị định này và Thông tư này có hiệu lực từ ngày nào?"
    repaired = _repair_verif_q(vq, "", answer, _QUESTION)
    assert "10/2023/NĐ-CP" in repaired, repaired
    assert "02/2023/TT-BTC" in repaired, repaired


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} cove tests passed")
