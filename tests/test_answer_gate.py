"""Unit tests for the graduated answer gate, using the user's real reported cases.

Claims now carry the three NLI probabilities; the gate decides 'contradicted'
by argmax (the NLI predicted class), not a probability cutoff.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from types import SimpleNamespace
from src.agents.answer_gate import decide


def _claim(e, n, c):
    """A claim with NLI probabilities (entailment, neutral, contradiction)."""
    return SimpleNamespace(entailment=e, neutral=n, contradiction=c,
                           supported=(e >= n and e >= c))

def _cove(claims, support_rate):
    return SimpleNamespace(claims=claims, support_rate=support_rate)

_SUP = (0.80, 0.15, 0.05)   # entailment argmax → supported
_NP  = (0.20, 0.70, 0.10)   # neutral argmax    → not_proven
_CON = (0.10, 0.20, 0.70)   # contradiction argmax → contradicted


def test_q1_high_support_no_contra_answers():
    claims = [_claim(*_SUP)] * 4 + [_claim(*_NP)]
    assert decide(_cove(claims, 0.80)).decision == "answer"

def test_q3_one_contradiction_hedges_not_abstains():
    # 2 supported + 1 contradicted (c argmax) + 2 not_proven, support 0.40 → HEDGE
    claims = [_claim(*_SUP), _claim(*_SUP), _claim(*_CON), _claim(*_NP), _claim(*_NP)]
    assert decide(_cove(claims, 0.40)).decision == "hedge"

def test_contradictions_hedge_not_abstain_by_default():
    # NLI contradiction is unreliable on this corpus → hedge (show flagged
    # answer), NOT hard-refuse, while ENABLE_HARD_ABSTAIN is False.
    claims = [_claim(0.149, 0.325, 0.526), _claim(0.067, 0.028, 0.905), _claim(*_SUP)]
    assert decide(_cove(claims, 0.20)).decision == "hedge"

def test_low_support_contradiction_hedges():
    claims = [_claim(*_CON), _claim(*_NP), _claim(*_NP)]
    assert decide(_cove(claims, 0.10)).decision == "hedge"

def test_hard_abstain_when_explicitly_enabled():
    # With the flag on and zero grounding anywhere → abstain.
    import src.agents.answer_gate as g
    claims = [_claim(*_NP), _claim(*_NP)]   # nothing supported
    g.ENABLE_HARD_ABSTAIN = True
    try:
        assert decide(_cove(claims, 0.0), SimpleNamespace(score=0.0)).decision == "abstain"
    finally:
        g.ENABLE_HARD_ABSTAIN = False

def test_q4_all_unproven_hedges_not_refuses():
    claims = [_claim(*_NP)] * 5
    assert decide(_cove(claims, 0.0)).decision == "hedge"

def test_retrieval_reject_when_no_relevant_docs():
    # low retrieval confidence + zero support → reject (docs don't contain answer)
    claims = [_claim(*_NP), _claim(*_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=0.05).decision == "abstain"

def test_no_reject_when_retrieval_confident_even_if_unsupported():
    # GDDS-like: right doc retrieved (high relevance) but NLI mislabelled →
    # must NOT reject (would kill a correct answer) → hedge.
    claims = [_claim(*_CON), _claim(*_CON), _claim(*_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=0.92).decision == "hedge"

def test_no_reject_when_support_present_despite_low_retrieval():
    claims = [_claim(*_SUP), _claim(*_SUP), _claim(*_NP)]
    assert decide(_cove(claims, 0.66), retrieval_confidence=0.05).decision == "answer"

def test_no_reject_when_confidence_unknown():
    claims = [_claim(*_NP), _claim(*_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=None).decision == "hedge"

def test_no_claims_defaults_to_answer():
    assert decide(SimpleNamespace(claims=[]), SimpleNamespace(score=0.5)).decision == "answer"

def test_no_claims_very_low_faith_hedges():
    assert decide(SimpleNamespace(claims=[]), SimpleNamespace(score=0.05)).decision == "hedge"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} answer-gate tests passed")
