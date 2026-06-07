"""Query router: pick the best retrieval strategy per query (LTR + heuristic).

Two modes, same interface:

  • Heuristic mode (default, zero-training)  — a transparent decision-matrix
    (Pugh-style) that scores each strategy from cheap query features. Works
    immediately with no data, and is the baseline a learned router must beat.

  • Trained mode  — if a learned model exists at MODEL_PATH (an sklearn-style
    classifier, e.g. XGBoost/LightGBM, pickled), `route()` uses it instead.
    Train it with scripts/train_router.py once the gold set is labeled; the
    router auto-upgrades on next load. No code change needed to switch modes.

Design note (why features, not full retrieval): routing must be cheap — it runs
*before* retrieval. So features are all derivable from the query text + the
query-understanding analysis we already computed; we never touch the store here.
"""
from __future__ import annotations

import pickle
import re
from functools import lru_cache
from pathlib import Path

STRATEGIES = ["naive", "hybrid", "reranker", "graph", "ppr", "agentic"]

# Where train_router.py writes the learned model (optional).
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "router.pkl"

# Fixed feature order — MUST match what train_router.py uses to build X.
FEATURE_NAMES = [
    "n_words",
    "n_doc_numbers",     # explicit số hiệu citations (100/2019/NĐ-CP)
    "n_citations",       # all extracted citations (incl. Điều/Khoản)
    "n_entities",
    "has_temporal",      # query carries a date/effectivity constraint
    "is_compound",       # multi-need question (decomposition gate)
    "has_amend_kw",      # sửa đổi / bổ sung / thay thế / bãi bỏ / hết hiệu lực
    "has_doctype",       # mentions Luật / Nghị định / Thông tư / …
]

_AMEND_KWS  = ("sửa đổi", "bổ sung", "thay thế", "bãi bỏ", "hết hiệu lực",
               "tham chiếu", "được quy định tại")
_DOCTYPE_RE = re.compile(
    r"(luật|bộ luật|nghị định|thông tư|quyết định|nghị quyết|pháp lệnh)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Feature extraction (cheap — no store, no model)
# ---------------------------------------------------------------------------

def extract_features(query: str, analysis=None) -> dict[str, float]:
    from src.retrieval.decompose import is_compound
    from src.retrieval.filters import doc_number_citations

    q          = query.lower()
    citations  = (getattr(analysis, "citations", None) or []) if analysis is not None else []
    entities   = (getattr(analysis, "entities", None) or []) if analysis is not None else []
    has_temporal = 1.0 if (analysis is not None and getattr(analysis, "temporal", None)) else 0.0

    return {
        "n_words":       float(len(query.split())),
        "n_doc_numbers": float(len(doc_number_citations(citations))),
        "n_citations":   float(len(citations)),
        "n_entities":    float(len(entities)),
        "has_temporal":  has_temporal,
        "is_compound":   1.0 if is_compound(query, analysis) else 0.0,
        "has_amend_kw":  1.0 if any(kw in q for kw in _AMEND_KWS) else 0.0,
        "has_doctype":   1.0 if _DOCTYPE_RE.search(query) else 0.0,
    }


def features_vector(feats: dict[str, float]) -> list[float]:
    """Dict → fixed-order vector (the representation the learned model expects)."""
    return [float(feats.get(name, 0.0)) for name in FEATURE_NAMES]


# ---------------------------------------------------------------------------
# Heuristic decision matrix (Pugh baseline)
# ---------------------------------------------------------------------------
# Each rule contributes weight to one or more strategies when its condition on
# the features holds. The strategy with the highest total wins; ties break by
# _PRIORITY (cheaper/safer strategies first). This is intentionally transparent
# and tunable — it is the baseline the learned router is measured against.
_PRIORITY = ["hybrid", "reranker", "agentic", "ppr", "graph", "naive"]


def heuristic_route(feats: dict[str, float]) -> str:
    scores = {s: 0.0 for s in STRATEGIES}
    amend    = feats["has_amend_kw"] > 0
    compound = feats["is_compound"] > 0

    # Amendment / cross-reference chains → graph-proximity (PPR), graph as peer.
    # This is the distinctive multi-hop case, so it dominates other signals.
    if amend:
        scores["ppr"]   += 4.0
        scores["graph"] += 2.5
    # Compound, multi-need → agentic (it owns decomposition + routing).
    if compound:
        scores["agentic"] += 4.0
    # Temporal constraint → hybrid (then temporal post-filter downstream).
    if feats["has_temporal"]:
        scores["hybrid"] += 2.0
    # Explicit document numbers → precise lexical match; reranker sharpens it.
    # Gated off for amendment queries (those are graph problems, not lookups).
    if feats["n_doc_numbers"] > 0 and not amend:
        scores["reranker"] += 2.0
        scores["hybrid"]   += 1.0
    # Many entities → broaden via agentic/ppr.
    if feats["n_entities"] >= 3:
        scores["agentic"] += 1.0
        scores["ppr"]     += 1.0
    # Short, single-fact question → reranker precision (only when there is no
    # stronger amendment/compound intent that should own the routing).
    if feats["n_words"] <= 12 and not compound and not amend:
        scores["reranker"] += 1.5
    # Always-on baseline mass so a featureless query still routes sensibly.
    scores["hybrid"]   += 1.0
    scores["reranker"] += 0.5

    best = max(scores.values())
    winners = [s for s in STRATEGIES if scores[s] == best]
    if len(winners) == 1:
        return winners[0]
    for s in _PRIORITY:          # deterministic tie-break
        if s in winners:
            return s
    return "hybrid"


# ---------------------------------------------------------------------------
# Learned model (optional) + unified route()
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _load_model():
    """Load the learned router model if present, else None (→ heuristic mode)."""
    if not MODEL_PATH.exists():
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        print(f"[router] could not load model ({exc}); using heuristic")
        return None


def route(query: str, analysis=None) -> str:
    """Return the chosen strategy name for `query`.

    Uses the learned model when available, otherwise the heuristic baseline.
    Always returns a valid strategy in STRATEGIES.
    """
    feats = extract_features(query, analysis)
    model = _load_model()
    if model is not None:
        try:
            pred = model.predict([features_vector(feats)])[0]
            pred = str(pred)
            if pred in STRATEGIES:
                return pred
        except Exception as exc:
            print(f"[router] model.predict failed ({exc}); using heuristic")
    return heuristic_route(feats)
