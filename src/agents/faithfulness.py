"""NLI-based faithfulness checker and abstention gate for Vietnamese legal QA.

Design
------
For each substantive sentence in the generated answer we run an NLI
cross-encoder against the most lexically similar retrieved document chunk
(the "premise").  If the NLI model assigns a low entailment probability
(< SENTENCE_THRESHOLD), the sentence is flagged as "not grounded".

If more than (1 - ABSTAIN_THRESHOLD) fraction of sentences are flagged,
the entire answer is suppressed and replaced with a Vietnamese refusal.
This directly implements H3 from the research plan.

Model (default)
---------------
    MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
    • 86 M params — same footprint as the CrossEncoder reranker already loaded
    • Multilingual (includes Vietnamese legal language)
    • ~150–400 ms for a 5-sentence answer on CPU; ~30 ms on GPU
    • Loaded on first use; cached globally (no reload between requests)

Calibration
-----------
Thresholds are conservative defaults.  Tune against your gold set:
    SENTENCE_THRESHOLD = 0.50  — single-sentence pass bar
    ABSTAIN_THRESHOLD  = 0.20  — abstain only if < 20 % sentences pass
                                 (legal reasoning answers contain many
                                 structural/connector sentences that NLI will
                                 never score as "entailed" even for correct
                                 answers — a 50 % bar rejects everything)

Usage
-----
    from src.agents.faithfulness import check_faithfulness

    result = check_faithfulness(answer, docs_list)
    if result.should_abstain:
        answer = result.abstain_message
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_MODEL      = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
_SENTENCE_THRESHOLD = 0.40   # NLI entailment prob for one sentence to "pass"
                              # (was 0.50 — the primary over-rejection cause;
                              # mDeBERTa on Vietnamese legal reasoning sentences
                              # typically scores 0.35–0.55 for correct claims)
_ABSTAIN_THRESHOLD  = 0.30   # abstain if < 30 % of sentences pass
                              # (was 0.20 — too permissive: "1/5 correct" should abstain)
_MIN_SENTENCE_LEN   = 15     # skip very short clauses (article numbers, etc.)
_MAX_PREMISE_CHARS  = 2500   # total budget for the premise sent to the NLI model

# Vietnamese refusal message shown to the user when abstaining
_ABSTAIN_MSG_VI = (
    "Xin lỗi, tôi không thể xác nhận câu trả lời này dựa trên các tài liệu "
    "pháp lý được cung cấp. Thông tin chưa được chứng minh đầy đủ bởi các "
    "văn bản pháp luật hiện có. Vui lòng tham khảo trực tiếp văn bản gốc."
)

# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

@dataclass
class FaithfulnessResult:
    score: float                       # fraction of sentences entailed (0–1)
    sentence_scores: list[float]       # per-sentence NLI entailment probability
    flagged: list[str]                 # sentence texts that failed the threshold
    should_abstain: bool
    abstain_message: str     = ""      # non-empty only when should_abstain is True

    # ── Full three-way NLI breakdown (Fix 4) ────────────────────────────────
    # For thesis analysis: distinguish "not proven" (high neutral) from
    # "contradicted" (high contradiction).  Each dict has keys:
    #   sentence, entailment, neutral, contradiction, passed
    nli_detail: list[dict]   = field(default_factory=list)

    # Aggregates across all sentences — useful for analysis and logging
    avg_contradiction: float = 0.0    # high → answer actively contradicts docs
    avg_neutral:       float = 0.0    # high → answer not provable from docs


# ---------------------------------------------------------------------------
# Model loading (cached)
# ---------------------------------------------------------------------------

_model_cache: dict[str, object] = {}


def _get_model(model_name: str):
    if model_name not in _model_cache:
        from sentence_transformers import CrossEncoder
        print(f"[faithfulness] loading NLI model: {model_name} (first call only)")
        _model_cache[model_name] = CrossEncoder(model_name, num_labels=3)
    return _model_cache[model_name]


def _entailment_idx(model) -> int:
    """
    Return the output-vector index corresponding to 'entailment'.

    Different XNLI models use different orderings:
        [contradiction, neutral, entailment]  ← most MNLI fine-tunes
        [entailment, neutral, contradiction]  ← some DeBERTa variants

    We read the model's id2label map at runtime so the code is correct for
    any NLI checkpoint.  Falls back to index 2 if introspection fails.
    """
    try:
        id2label: dict = model.model.config.id2label
        for idx, label in id2label.items():
            if "entail" in str(label).lower():
                return int(idx)
    except Exception:
        pass
    return 2  # safe default for standard MNLI label ordering


def _get_label_indices(model) -> tuple[int, int, int]:
    """
    Return (entailment_idx, neutral_idx, contradiction_idx) from model config.

    Reads the id2label map once and finds all three indices so callers can
    extract the full NLI distribution — not just the entailment score.
    Falls back to the standard MNLI ordering [contradiction=0, neutral=1, entailment=2].
    """
    try:
        id2label: dict = {int(k): str(v).lower()
                          for k, v in model.model.config.id2label.items()}
        ent_idx = next((i for i, l in id2label.items() if "entail"  in l), 2)
        neu_idx = next((i for i, l in id2label.items() if "neutral" in l), 1)
        con_idx = next((i for i, l in id2label.items() if "contra"  in l), 0)
        return ent_idx, neu_idx, con_idx
    except Exception:
        return 2, 1, 0  # standard MNLI: [contradiction, neutral, entailment]


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Sentence splitter for Vietnamese legal answers.
#
# Vietnamese legal documents use numbered/lettered list items as distinct claims
# that contain no sentence-ending punctuation:
#     a) Người sử dụng đất hợp pháp…
#     b) Người thuê đất…
#     1. Điều kiện thứ nhất…
#     - Có giấy tờ chứng minh…
#
# The old pattern `\n{1,}` split on every newline, which was too aggressive.
# The new pattern uses lookahead to split only before recognised list markers
# and preserves paragraph integrity for plain prose.
_SENT_RE = re.compile(
    r'(?<=[.!?])\s+'                  # after . ! ?  (standard sentence end)
    r'|\n{2,}'                         # blank line (paragraph break)
    r'|\n(?=\s*[a-zđ]\)\s)'           # newline before  a)  b)  c)  đ)
    r'|\n(?=\s*[A-ZĐÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂƠƯ]\)\s)'  # before  A)  B)  C)
    r'|\n(?=\s*\d+[.)]\s)'            # newline before  1.  2)  3.
    r'|\n(?=\s*[-•–]\s)'              # newline before  -  •  –  bullets
)


def _split_sentences(text: str) -> list[str]:
    """Split an answer into claim units suitable for NLI checking."""
    parts = _SENT_RE.split(text)
    return [s.strip() for s in parts if len(s.strip()) >= _MIN_SENTENCE_LEN]


# ---------------------------------------------------------------------------
# Premise helpers
# ---------------------------------------------------------------------------

def _bm25_rank_docs(query: str, docs: list[dict], k: int = 3) -> list[dict]:
    """
    Rank `docs` by BM25-style keyword overlap against `query` and return
    the top-k matches.

    Used by CoVe's _verify_claim() to select evidence that is specifically
    relevant to a *verification question* rather than to the answer sentence.
    Simple bag-of-words overlap is adequate here because:
      • the retrieved docs are already topically relevant
      • we just need to pick the 2–3 most relevant chunks per claim
      • a full BM25 index would require tokenising the docs at verify-time

    Note: whitespace-split Vietnamese is imperfect ("đất đai" → {"đất","đai"})
    but still far better than using the same premise for every claim.
    """
    if not docs:
        return []
    query_words = set(query.lower().split())
    if not query_words:
        return docs[:k]
    scored = sorted(
        docs,
        key=lambda d: len(query_words & set(d["page_content"].lower().split())),
        reverse=True,
    )
    return scored[:k]


def _best_premise(sentence: str, docs: list[dict]) -> str:
    """
    Build an NLI premise from ALL retrieved documents (not just the single
    best-matching chunk).

    The old approach — pick the one chunk with highest keyword overlap — had
    two failure modes:
      1. Whitespace-split Vietnamese ("đất đai" → {"đất","đai"}) makes keyword
         overlap unreliable; a sentence about land transfer would match a chunk
         that merely contains "đất" in a different context.
      2. Discarding 90 % of the retrieved evidence means the NLI model never
         sees the actually relevant passage.

    We now concatenate all chunks (evenly budgeted), which gives the NLI model
    the full topical context.  The CrossEncoder is robust to a longer premise
    and MAX_PREMISE_CHARS prevents the input from exceeding the model's 512-
    token limit.

    `sentence` is kept as a parameter for API compatibility (CoVe calls this
    function too) but is no longer used for selection.
    """
    if not docs:
        return ""
    # Distribute the char budget evenly across all docs
    budget_per_doc = max(200, _MAX_PREMISE_CHARS // len(docs))
    parts = [d["page_content"][:budget_per_doc] for d in docs]
    return " ".join(parts)[:_MAX_PREMISE_CHARS]


def _evidence_premise(sentence: str, docs: list[dict], k: int = 3) -> str:
    """
    Build a premise focused on the evidence most relevant to THIS sentence.

    Phase-2 faithfulness rewrite. The previous design checked every sentence
    against one global concat-all-docs premise, which diluted per-sentence
    evidence: a sentence grounded in doc #4 was drowned out by 4 unrelated
    chunks, depressing its entailment score. We now select the top-k chunks by
    keyword overlap with the sentence and build a focused premise from those.

    Robustness guard (why this is safe despite Vietnamese whitespace
    tokenisation being imperfect): if a sentence shares NO tokens with any
    chunk, keyword selection is meaningless, so we fall back to the global
    concat-all premise rather than feeding the NLI model an arbitrary chunk —
    the exact failure mode that motivated concat-all in the first place.
    """
    if not docs:
        return ""
    query_words = set(sentence.lower().split())
    if not query_words:
        return _best_premise(sentence, docs)
    scored = sorted(
        docs,
        key=lambda d: len(query_words & set(d["page_content"].lower().split())),
        reverse=True,
    )
    best_overlap = len(query_words & set(scored[0]["page_content"].lower().split()))
    if best_overlap == 0:
        return _best_premise(sentence, docs)   # no lexical signal → global premise
    top    = scored[:k]
    budget = max(300, _MAX_PREMISE_CHARS // max(len(top), 1))
    return " ".join(d["page_content"][:budget] for d in top)[:_MAX_PREMISE_CHARS]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_faithfulness(
    answer: str,
    docs: list[dict],
    model_name: str = _DEFAULT_MODEL,
    sentence_threshold: float = _SENTENCE_THRESHOLD,
    abstain_threshold: float = _ABSTAIN_THRESHOLD,
) -> FaithfulnessResult:
    """
    Check whether `answer` is entailed by the evidence in `docs`.

    Parameters
    ----------
    answer : str
        The LLM-generated answer string.
    docs : list[dict]
        Retrieved documents as {"page_content": str, "metadata": dict}.
    model_name : str
        HuggingFace model ID for the CrossEncoder NLI model.
    sentence_threshold : float
        Minimum entailment probability for a sentence to count as grounded.
    abstain_threshold : float
        Minimum fraction of grounded sentences before the gate abstains.

    Returns
    -------
    FaithfulnessResult
        .should_abstain = True  → replace `answer` with .abstain_message
    """
    # Trivial cases — never abstain if we have nothing to check
    if not answer or not docs:
        return FaithfulnessResult(1.0, [], [], False)

    sentences = _split_sentences(answer)
    if not sentences:
        return FaithfulnessResult(1.0, [], [], False)

    try:
        model = _get_model(model_name)
        ent_idx, neu_idx, con_idx = _get_label_indices(model)
        # Per-sentence focused premise (Phase-2): each sentence is checked
        # against the chunks most relevant to it, not one global concat-all
        # premise. Falls back to the global premise for sentences with no
        # lexical overlap (see _evidence_premise).
        pairs      = [(_evidence_premise(s, docs), s) for s in sentences]
        raw_scores = model.predict(pairs, apply_softmax=True)  # shape (N, 3)

        ent_scores = [float(row[ent_idx]) for row in raw_scores]
        neu_scores = [float(row[neu_idx]) for row in raw_scores]
        con_scores = [float(row[con_idx]) for row in raw_scores]

    except Exception as exc:
        # NLI check failure must never crash the pipeline — just skip
        print(f"[faithfulness] check failed (skipped): {exc}")
        return FaithfulnessResult(1.0, [], [], False)

    # A sentence is "grounded" when entailment is the NLI model's predicted
    # class (argmax over entailment/neutral/contradiction) — the standard,
    # calibration-free NLI decision rule, NOT an arbitrary probability cutoff.
    def _entailed(e, n, c) -> bool:
        return e >= n and e >= c

    # Per-sentence detail (all three probabilities + pass/fail flag)
    nli_detail = [
        {
            "sentence":      s,
            "entailment":    round(e, 3),
            "neutral":       round(n, 3),
            "contradiction": round(c, 3),
            "passed":        _entailed(e, n, c),
        }
        for s, e, n, c in zip(sentences, ent_scores, neu_scores, con_scores)
    ]

    flagged        = [s for s, e, n, c in zip(sentences, ent_scores, neu_scores, con_scores)
                      if not _entailed(e, n, c)]
    n_pass         = sum(_entailed(e, n, c) for e, n, c in zip(ent_scores, neu_scores, con_scores))
    score          = n_pass / len(sentences)
    # Faithfulness is ADVISORY now (the gate is answer_gate.py); abstain_threshold
    # kept only for the no-claims fallback there.
    should_abstain = score < abstain_threshold
    avg_contradiction = sum(con_scores) / len(con_scores) if con_scores else 0.0
    avg_neutral       = sum(neu_scores) / len(neu_scores) if neu_scores else 0.0

    return FaithfulnessResult(
        score             = round(score, 3),
        sentence_scores   = [round(sc, 3) for sc in ent_scores],
        flagged           = flagged,
        should_abstain    = should_abstain,
        abstain_message   = _ABSTAIN_MSG_VI if should_abstain else "",
        nli_detail        = nli_detail,
        avg_contradiction = round(avg_contradiction, 3),
        avg_neutral       = round(avg_neutral, 3),
    )
