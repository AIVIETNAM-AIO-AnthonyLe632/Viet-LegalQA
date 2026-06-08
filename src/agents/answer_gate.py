"""Answer-acceptance gate — graduated decision: answer / hedge / abstain.

Replaces the previous OR-of-two-hard-vetoes (sentence-level faithfulness OR any
CoVe contradiction), which over-refused. Two structural problems it fixes:

  1. Double jeopardy — a CoVe-perfect answer could still be killed by the noisy
     sentence-level faithfulness gate (structured legal answers have many
     connective/list/summary sentences NLI never entails). Faithfulness is now
     ADVISORY (shown in the XAI panel), not a veto.
  2. "Any contradiction → refuse" — a single borderline NLI contradiction could
     veto several strongly-supported claims. mDeBERTa over-predicts contradiction
     on Vietnamese legal text, so we now require contradictions to be *strong*
     (and either multiple, or paired with low support) before refusing.

Instead of refusing outright on partial grounding, we HEDGE: return the
CoVe-revised answer (which already flags unverified claims with [Cần xác nhận])
plus a low-confidence notice — showing a flagged answer beats showing nothing.

⚠ Thresholds below are TIER-1 HEURISTICS (a transparent decision matrix), not
calibrated. The principled upgrade is to label ~50–100 (answer, should_abstain)
examples and fit the operating point with a confusion matrix / ROC (cost-weighted
for legal: a wrong answer shown is worse than a good answer withheld) or a small
logistic abstention classifier over these same signals. Keep them here so that
calibration changes one file.
"""
from __future__ import annotations

from dataclasses import dataclass

# ── Decision-policy operating points (NOT NLI thresholds) ────────────────────
# A claim's verdict is the NLI model's PREDICTED CLASS (argmax) — see
# Claim.status. The numbers below are a cost-sensitive *decision policy* over
# those predicted classes (how many contradictions before refusing, what support
# level is "good"). They are explicit operating points, the kind every decision
# system has, and are the parameters Phase-2 calibration (ROC / cost curve)
# tunes — they do NOT slice the NLI probabilities.
#
# Requiring ≥2 model-predicted contradictions (not 1) makes the gate robust to
# the occasional NLI false-contradiction on Vietnamese legal text.
GOOD_SUPPORT      = 0.50   # entailment-support at/above this → answer
MIN_FAITH_NOCLAIM = 0.15   # very-low sentence grounding bar (no-claims / degenerate)

# ── Hard refusal is DISABLED by default ──────────────────────────────────────
# Diagnostic finding (logged): on this corpus mDeBERTa confidently
# FALSE-CONTRADICTS correct, well-grounded legal claims (contradiction ≥ 0.85 on
# accurate statements of BLDS Điều 117, with the right document retrieved). It
# conflates "not in the selected evidence chunk" with "the documents disprove
# this". Refusing on that signal causes false refusals of correct answers.
#
# Until the contradiction signal is calibrated/repaired (better per-claim
# evidence selection + Tier-2 confusion-matrix calibration), we HEDGE — show the
# CoVe-flagged answer with a low-confidence notice — instead of hiding it. Flip
# this to True once the signal is trustworthy to restore automatic refusal.
ENABLE_HARD_ABSTAIN = False

# ── Retrieval-confidence reject (the reliable no-evidence guard) ─────────────
# Distinct from the NLI signal: if the BEST retrieved document is barely relevant
# to the query, the corpus genuinely doesn't contain the answer, so we refuse.
# `retrieval_confidence` is the reranker relevance of the top doc, normalised to
# 0–1 (sigmoid of the CrossEncoder score). This is the trustworthy signal for
# "the documents don't contain the answer" — unlike NLI contradiction, a low
# retrieval score cannot be a correct-but-mislabelled answer (a correct answer's
# source doc ranks high). We additionally require zero verified support, so it
# only fires when retrieval AND verification both find nothing.
#
# RETRIEVAL_MIN_CONF is conservative and SHOULD be calibrated on the score
# distribution of relevant-vs-irrelevant retrievals (same Tier-2 approach).
ENABLE_RETRIEVAL_REJECT = True
RETRIEVAL_MIN_CONF      = 0.15

# Prepended to a hedged answer (Vietnamese), so the user knows it's low-confidence.
LOW_CONFIDENCE_NOTICE_VI = (
    "⚠️ Lưu ý: Câu trả lời dưới đây CHƯA được xác minh đầy đủ bởi các tài liệu "
    "pháp lý được truy xuất. Một số nội dung được đánh dấu [Cần xác nhận]. "
    "Vui lòng đối chiếu với văn bản gốc.\n\n"
)


@dataclass
class GateDecision:
    decision: str   # "answer" | "hedge" | "abstain"
    reason:   str
    n_contradicted: int = 0
    support_rate:   float = 0.0


def _is_contradicted(c) -> bool:
    """True if contradiction is the NLI model's predicted class (argmax)."""
    e = float(getattr(c, "entailment", 0.0) or 0.0)
    n = float(getattr(c, "neutral", 0.0) or 0.0)
    con = float(getattr(c, "contradiction", 0.0) or 0.0)
    return con > 0.0 and con >= e and con >= n


def decide(cove_result, faith_result=None, retrieval_confidence=None) -> GateDecision:
    """Decide whether to answer, hedge, or abstain.

    Signals:
      • retrieval_confidence — relevance (0–1) of the BEST retrieved doc. Low =
        the documents don't contain the answer → the reliable reject signal.
      • CoVe claim-level support — the primary answer/hedge signal.
      • faithfulness (sentence-NLI) — advisory only (no-claims fallback).
    """
    claims       = list(getattr(cove_result, "claims", []) or []) if cove_result else []
    support_rate = float(getattr(cove_result, "support_rate", 0.0) or 0.0)
    n_contra     = sum(1 for c in claims if _is_contradicted(c))
    n_supported  = sum(1 for c in claims if getattr(c, "supported", False))
    faith_score  = float(getattr(faith_result, "score", 0.0) or 0.0)

    # 0) Retrieval-confidence reject: the corpus has no relevant evidence.
    #    Fires only when the top doc is barely relevant AND nothing was
    #    verified-supported — so a correct-but-NLI-mislabelled answer (whose
    #    source doc ranks HIGH) is never rejected here.
    if (ENABLE_RETRIEVAL_REJECT and retrieval_confidence is not None
            and retrieval_confidence < RETRIEVAL_MIN_CONF and support_rate <= 0.0):
        return GateDecision("abstain",
                            f"no relevant documents retrieved "
                            f"(top relevance {retrieval_confidence:.0%})",
                            n_contra, support_rate)

    # ── No claims (CoVe skipped / very short answer) → lean toward answering ──
    if not claims:
        if faith_score and faith_score < MIN_FAITH_NOCLAIM:
            return GateDecision("hedge", "no claims extracted; very low sentence grounding")
        return GateDecision("answer", "no claims to verify")

    # 1) Strong entailment support → answer as-is. (Support, not contradiction,
    #    is the signal we trust — see the diagnostic note above.)
    if support_rate >= GOOD_SUPPORT:
        return GateDecision("answer",
                            f"support {support_rate:.0%}",
                            n_contra, support_rate)

    # 2) Hard refusal only if explicitly enabled AND nothing is grounded by ANY
    #    measure (no supported claim, no entailed sentence). Disabled by default
    #    because the NLI contradiction signal is unreliable on this corpus.
    if ENABLE_HARD_ABSTAIN and n_supported == 0 and faith_score <= MIN_FAITH_NOCLAIM:
        return GateDecision("abstain",
                            "no grounding found in retrieved documents",
                            n_contra, support_rate)

    # 3) Everything else → HEDGE: show the CoVe-flagged answer with a
    #    low-confidence notice instead of refusing. The NLI may have
    #    false-contradicted correct claims, so we surface the answer + the
    #    uncertainty and let the reader judge, rather than hiding it.
    note = f"support {support_rate:.0%}"
    if n_contra:
        note += f", {n_contra} flagged-contradicted (NLI advisory — unreliable here)"
    return GateDecision("hedge", f"partial/uncertain grounding ({note})",
                        n_contra, support_rate)
