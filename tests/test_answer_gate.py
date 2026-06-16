"""Unit tests for the graduated answer gate, using the user's real reported cases.

Claims carry boolean supported/contradicted flags set by CoVe's LLM judgment.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from types import SimpleNamespace
from src.agents.answer_gate import decide


def _claim(supported: bool, contradicted: bool = False):
    """A claim with LLM verdict flags."""
    return SimpleNamespace(supported=supported, contradicted=contradicted)

def _cove(claims, support_rate):
    return SimpleNamespace(claims=claims, support_rate=support_rate)

# Convenience aliases matching the old three-way names
_SUP = dict(supported=True,  contradicted=False)   # LLM: supported
_NP  = dict(supported=False, contradicted=False)   # LLM: not_proven
_CON = dict(supported=False, contradicted=True)    # LLM: contradicted


def test_q1_high_support_no_contra_answers():
    claims = [_claim(**_SUP)] * 4 + [_claim(**_NP)]
    assert decide(_cove(claims, 0.80)).decision == "answer"

def test_q3_one_contradiction_hedges_not_abstains():
    # 2 supported + 1 contradicted (c argmax) + 2 not_proven, support 0.40 → HEDGE
    claims = [_claim(**_SUP), _claim(**_SUP), _claim(**_CON), _claim(**_NP), _claim(**_NP)]
    assert decide(_cove(claims, 0.40)).decision == "hedge"

def test_contradictions_hedge_not_abstain_by_default():
    # LLM-judged contradictions may be wrong → hedge (show flagged
    # answer), NOT hard-refuse, while ENABLE_HARD_ABSTAIN is False.
    claims = [_claim(**_CON), _claim(**_CON), _claim(**_SUP)]
    assert decide(_cove(claims, 0.20)).decision == "hedge"

def test_low_support_contradiction_hedges():
    claims = [_claim(**_CON), _claim(**_NP), _claim(**_NP)]
    assert decide(_cove(claims, 0.10)).decision == "hedge"

def test_hard_abstain_when_explicitly_enabled():
    # With the flag on and no supported claims → abstain.
    import src.agents.answer_gate as g
    claims = [_claim(**_NP), _claim(**_NP)]   # nothing supported
    g.ENABLE_HARD_ABSTAIN = True
    try:
        assert decide(_cove(claims, 0.0)).decision == "abstain"
    finally:
        g.ENABLE_HARD_ABSTAIN = False

def test_q4_all_unproven_hedges_not_refuses():
    claims = [_claim(**_NP)] * 5
    assert decide(_cove(claims, 0.0)).decision == "hedge"

def test_retrieval_reject_when_no_relevant_docs():
    # low retrieval confidence + zero support → reject (docs don't contain answer)
    claims = [_claim(**_NP), _claim(**_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=0.05).decision == "abstain"

def test_no_reject_when_retrieval_confident_even_if_unsupported():
    # GDDS-like: right doc retrieved (high relevance) but NLI mislabelled →
    # must NOT reject (would kill a correct answer) → hedge.
    claims = [_claim(**_CON), _claim(**_CON), _claim(**_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=0.92).decision == "hedge"

def test_no_reject_when_support_present_despite_low_retrieval():
    claims = [_claim(**_SUP), _claim(**_SUP), _claim(**_NP)]
    assert decide(_cove(claims, 0.66), retrieval_confidence=0.05).decision == "answer"

def test_no_reject_when_confidence_unknown():
    claims = [_claim(**_NP), _claim(**_NP)]
    assert decide(_cove(claims, 0.0), retrieval_confidence=None).decision == "hedge"

def test_no_claims_defaults_to_answer():
    assert decide(SimpleNamespace(claims=[])).decision == "answer"


# ── Evidence-coverage gate (required-evidence concept) ───────────────────────

def test_coverage_partial_downgrades_supported_answer_to_hedge():
    # Claims well-supported (0.80) but the reasoner found NO basis for 1 of 3
    # required sub-issues → the answer is incomplete → HEDGE, not a clean answer.
    claims = [_claim(**_SUP)] * 4
    cov = {"n_subissues": 3, "n_uncovered": 1, "n_covered": 2, "coverage_rate": 2 / 3}
    assert decide(_cove(claims, 0.80), coverage=cov).decision == "hedge"

def test_coverage_full_grounding_still_answers():
    # All sub-issues grounded → coverage is a no-op, strong support → answer.
    claims = [_claim(**_SUP)] * 4
    cov = {"n_subissues": 3, "n_uncovered": 0, "n_covered": 3, "coverage_rate": 1.0}
    assert decide(_cove(claims, 0.80), coverage=cov).decision == "answer"

def test_coverage_total_failure_abstains():
    # No basis for ANY sub-issue + weak support → the required evidence is absent
    # → abstain (the "missing evidence" case, distinct from contradiction).
    claims = [_claim(**_NP), _claim(**_NP)]
    cov = {"n_subissues": 2, "n_uncovered": 2, "n_covered": 0, "coverage_rate": 0.0}
    assert decide(_cove(claims, 0.0), coverage=cov).decision == "abstain"

def test_coverage_total_failure_yields_to_strong_support():
    # If support is somehow strong, total-coverage-failure abstain does NOT fire
    # (we only abstain when support is also weak).
    claims = [_claim(**_SUP)] * 3
    cov = {"n_subissues": 2, "n_uncovered": 2, "n_covered": 0, "coverage_rate": 0.0}
    assert decide(_cove(claims, 0.80), coverage=cov).decision == "hedge"

def test_coverage_none_is_noop():
    # No coverage signal (atomic path) → behaviour identical to before.
    claims = [_claim(**_SUP)] * 4 + [_claim(**_NP)]
    assert decide(_cove(claims, 0.80), coverage=None).decision == "answer"
    assert decide(_cove(claims, 0.80), coverage={}).decision == "answer"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  PASS  {fn.__name__}")
    print(f"\n{len(fns)}/{len(fns)} answer-gate tests passed")
