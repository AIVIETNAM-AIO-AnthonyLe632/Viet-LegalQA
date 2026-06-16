"""Answer-acceptance gate — graduated decision: answer / hedge / abstain.

Replaces an earlier OR-of-two-hard-vetoes design that over-refused. Key changes:

  1. No NLI model — CoVe now uses LLM judgment for claim verdicts; the gate
     reads the three-way status (supported / contradicted / not_proven) set by
     _verify_claim, not raw NLI probabilities.
  2. "Any contradiction → refuse" is disabled by default — a single LLM-judged
     contradiction may be wrong (evidence chunk too narrow, paraphrase mismatch).
     We hedge instead: show the CoVe-annotated answer with a notice.

Instead of refusing outright on partial grounding, we HEDGE: return the
CoVe-annotated answer (which already flags unverified claims with [Cần xác nhận])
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

# ── Decision-policy operating points ─────────────────────────────────────────
# A claim's verdict is the three-way status set by CoVe's _verify_claim
# (supported / contradicted / not_proven). The numbers below are a cost-sensitive
# *decision policy* over those verdicts. They are explicit operating points,
# the kind every decision system has, and are the parameters Phase-2 calibration
# (ROC / cost curve) tunes.
GOOD_SUPPORT = 0.50   # support rate at/above this → answer

# ── Hard refusal is DISABLED by default ──────────────────────────────────────
# A single LLM-judged contradiction may be wrong (evidence chunk too narrow,
# paraphrase mismatch, off-topic provision). We hedge instead of refusing, so
# a flagged-but-correct answer is shown rather than hidden.
# Flip to True once the contradiction signal is trusted on this corpus.
ENABLE_HARD_ABSTAIN = False

# ── Retrieval-confidence reject (the reliable no-evidence guard) ─────────────
# If the BEST retrieved document is barely relevant to the query, the corpus
# genuinely doesn't contain the answer. `retrieval_confidence` is the reranker
# relevance of the top doc, normalised to 0–1 (sigmoid of CrossEncoder score).
# A low retrieval score is the trustworthy "documents don't contain the answer"
# signal: a correct answer's source document ranks high regardless of how the
# LLM judged the individual claims. We additionally require zero verified support
# so it only fires when both retrieval and verification find nothing.
ENABLE_RETRIEVAL_REJECT = True
RETRIEVAL_MIN_CONF      = 0.15

# Prepended to a hedged answer (Vietnamese), so the user knows it's low-confidence.
LOW_CONFIDENCE_NOTICE_VI = (
    "⚠️ Lưu ý: Câu trả lời dưới đây CHƯA được xác minh đầy đủ bởi các tài liệu "
    "pháp lý được truy xuất. Một số nội dung được đánh dấu [Cần xác nhận]. "
    "Vui lòng đối chiếu với văn bản gốc.\n\n"
)

# Vietnamese refusal message shown to the user when the gate abstains.
_ABSTAIN_MSG_VI = (
    "Xin lỗi, tôi không thể xác nhận câu trả lời này dựa trên các tài liệu "
    "pháp lý được cung cấp. Thông tin chưa được chứng minh đầy đủ bởi các "
    "văn bản pháp luật hiện có. Vui lòng tham khảo trực tiếp văn bản gốc."
)


# ── Evidence-coverage gate (required-evidence concept) ───────────────────────
# CoVe support / contradiction only judge the claims the answer ACTUALLY MADE —
# they are blind to a *required* law that was never retrieved (missing evidence
# ≠ contradictory evidence). The reasoner already detects this per sub-issue
# (it emits "Không tìm thấy căn cứ" for an ungrounded sub-issue); reasoner.py
# turns that into a coverage dict. Here we let it cap the decision:
#   • ANY uncovered sub-issue → never a clean "answer" (downgrade to hedge),
#     even if the claims that WERE made are well supported.
#   • ALL sub-issues uncovered + weak support → abstain (nothing is grounded).
# Coverage is only present on the structured/compound path; atomic answers carry
# no coverage signal and are unaffected. Like the rest of this file, this is a
# Tier-1 heuristic awaiting calibration.
ENABLE_COVERAGE_GATE = True


@dataclass
class GateDecision:
    decision: str   # "answer" | "hedge" | "abstain"
    reason:   str
    n_contradicted: int = 0
    support_rate:   float = 0.0
    n_uncovered:    int = 0
    n_subissues:    int = 0


def _coverage_shortfall(coverage) -> tuple[int, int]:
    """Return (n_uncovered, n_subissues) from a reasoner coverage dict.

    (0, 0) means "no coverage signal" (atomic path / coverage disabled) and the
    gate behaves exactly as before.
    """
    if not ENABLE_COVERAGE_GATE or not isinstance(coverage, dict):
        return 0, 0
    n_subs = int(coverage.get("n_subissues", 0) or 0)
    n_unc  = int(coverage.get("n_uncovered", 0) or 0)
    return (n_unc if n_subs else 0), n_subs


def _is_contradicted(c) -> bool:
    """True if the claim's LLM verdict is 'contradicted'."""
    return bool(getattr(c, "contradicted", False))


def decide(cove_result, retrieval_confidence=None,
           coverage=None) -> GateDecision:
    """Decide whether to answer, hedge, or abstain.

    Signals:
      • retrieval_confidence — relevance (0–1) of the BEST retrieved doc. Low =
        the documents don't contain the answer → the reliable reject signal.
      • CoVe claim-level support — the primary answer/hedge signal.
      • coverage — reasoner's per-sub-issue evidence coverage (required-evidence
        concept): how many legal sub-issues had NO basis in the retrieved docs.
    """
    claims       = list(getattr(cove_result, "claims", []) or []) if cove_result else []
    support_rate = float(getattr(cove_result, "support_rate", 0.0) or 0.0)
    n_contra     = sum(1 for c in claims if _is_contradicted(c))
    n_supported  = sum(1 for c in claims if getattr(c, "supported", False))
    n_uncovered, n_subissues = _coverage_shortfall(coverage)

    # 0) Retrieval-confidence reject: the corpus has no relevant evidence.
    #    Fires only when the top doc is barely relevant AND nothing was
    #    verified-supported — so a correct answer whose source doc ranks
    #    high is never rejected here.
    if (ENABLE_RETRIEVAL_REJECT and retrieval_confidence is not None
            and retrieval_confidence < RETRIEVAL_MIN_CONF and support_rate <= 0.0):
        return GateDecision("abstain",
                            f"no relevant documents retrieved "
                            f"(top relevance {retrieval_confidence:.0%})",
                            n_contra, support_rate, n_uncovered, n_subissues)

    # 0b) Coverage reject: the reasoner found NO legal basis for ANY sub-issue
    #     and the claims it did make aren't strongly supported → the required
    #     evidence simply isn't here. (Distinct from contradiction; this is the
    #     "missing evidence" case the gate was previously blind to.)
    if (n_subissues and n_uncovered >= n_subissues and support_rate < GOOD_SUPPORT):
        return GateDecision("abstain",
                            f"no legal basis found for any of {n_subissues} sub-issue(s)",
                            n_contra, support_rate, n_uncovered, n_subissues)

    # ── No claims (CoVe skipped / very short answer) → lean toward answering ──
    if not claims:
        return GateDecision("answer", "no claims to verify",
                            n_contra, support_rate, n_uncovered, n_subissues)

    # 1) Strong entailment support → answer. BUT if the reasoner flagged a
    #    required sub-issue as ungrounded, the answer is incomplete even when the
    #    claims it made are well supported → cap at HEDGE, never a clean answer.
    if support_rate >= GOOD_SUPPORT:
        if n_uncovered >= 1:
            return GateDecision("hedge",
                                f"support {support_rate:.0%} but {n_uncovered}/{n_subissues} "
                                f"sub-issue(s) lack legal basis in retrieved docs",
                                n_contra, support_rate, n_uncovered, n_subissues)
        return GateDecision("answer",
                            f"support {support_rate:.0%}",
                            n_contra, support_rate, n_uncovered, n_subissues)

    # 2) Hard refusal only if explicitly enabled AND no claim is supported.
    #    Disabled by default — LLM-judged contradictions can be wrong.
    if ENABLE_HARD_ABSTAIN and n_supported == 0:
        return GateDecision("abstain",
                            "no grounding found in retrieved documents",
                            n_contra, support_rate, n_uncovered, n_subissues)

    # 3) Everything else → HEDGE: show the CoVe-annotated answer with a
    #    low-confidence notice rather than hiding it.
    note = f"support {support_rate:.0%}"
    if n_uncovered:
        note += f", {n_uncovered}/{n_subissues} sub-issue(s) ungrounded"
    if n_contra:
        note += f", {n_contra} flagged-contradicted (LLM judgment — verify against source)"
    return GateDecision("hedge", f"partial/uncertain grounding ({note})",
                        n_contra, support_rate, n_uncovered, n_subissues)
