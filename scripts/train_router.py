"""Train the learning-to-rank query router from the labeled gold set.

Pipeline:
  1. For each labeled gold query, run every retrieval strategy and score it
     (recall@k, tie-broken by ndcg@k) → the best strategy is the training label.
  2. Extract the cheap query features (src.retrieval.router.extract_features),
     using query-understanding analysis when available.
  3. Train a classifier (XGBoost if installed, else sklearn GradientBoosting)
     mapping features → best strategy, and pickle it to models/router.pkl.

Once written, src.retrieval.router.route() auto-loads it (no code change).
Until then, route() uses the transparent heuristic baseline.

Usage:
    python scripts/train_router.py --recall-k 5 --ndcg-k 10
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()


def main():
    ap = argparse.ArgumentParser(description="Train the LTR query router")
    ap.add_argument("--recall-k", type=int, default=5)
    ap.add_argument("--ndcg-k", type=int, default=10)
    ap.add_argument("--min-per-class", type=int, default=2,
                    help="Drop strategy labels with fewer than this many examples")
    args = ap.parse_args()

    from src.evaluation.gold_set import load_gold_set
    from src.evaluation.metrics import recall_at_k, ndcg_at_k
    from src.evaluation.benchmark import STRATEGIES
    from src.retrieval.router import (
        extract_features, features_vector, FEATURE_NAMES, MODEL_PATH,
    )

    # query-understanding is optional; routing features degrade gracefully without it
    try:
        from src.agents.query_understanding import analyze_query
    except Exception:
        analyze_query = None

    gold = [e for e in load_gold_set()
            if e.get("expected_doc_ids") and e.get("label_status") != "needs_review"]
    print(f"[train_router] {len(gold)} labeled gold queries")

    X: list[list[float]] = []
    y: list[str]         = []

    for i, e in enumerate(gold):
        q        = e["question"]
        relevant = e["expected_doc_ids"]

        # Label: best strategy by recall@k, tie-broken by ndcg@k.
        best_strat, best_key = None, (-1.0, -1.0)
        for name, fn in STRATEGIES.items():
            try:
                docs = fn(q, k=max(args.recall_k, args.ndcg_k))
                ids  = [d.metadata.get("doc_id", "") for d in docs]
                key  = (recall_at_k(ids, relevant, args.recall_k),
                        ndcg_at_k(ids, relevant, args.ndcg_k))
            except Exception as exc:
                print(f"  [{i}] {name} failed: {exc}")
                key = (-1.0, -1.0)
            if key > best_key:
                best_key, best_strat = key, name

        if best_strat is None or best_key[0] <= 0:
            # No strategy retrieved a relevant doc — uninformative for routing.
            continue

        analysis = analyze_query(q) if analyze_query else None
        X.append(features_vector(extract_features(q, analysis)))
        y.append(best_strat)
        print(f"  [{i}] best={best_strat}  recall@{args.recall_k}={best_key[0]:.2f}  ::  {q[:45]}")

    if len(X) < 8:
        print(f"[train_router] only {len(X)} usable examples — too few to train a "
              f"reliable router. Keep using the heuristic baseline (route() already "
              f"falls back to it). Improve corpus/labels first.")
        return

    # Drop ultra-rare classes the model can't learn from.
    from collections import Counter
    counts = Counter(y)
    keep   = {c for c, n in counts.items() if n >= args.min_per_class}
    XY     = [(x, lbl) for x, lbl in zip(X, y) if lbl in keep]
    X, y   = [x for x, _ in XY], [lbl for _, lbl in XY]
    print(f"[train_router] class distribution after pruning: {Counter(y)}")

    # Train: prefer XGBoost, fall back to sklearn (always available via deps).
    model = _fit_model(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"[train_router] saved → {MODEL_PATH}")
    print(f"[train_router] features: {FEATURE_NAMES}")
    print("[train_router] router.route() will now use the learned model.")


def _fit_model(X, y):
    try:
        from xgboost import XGBClassifier
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder().fit(y)
        clf = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.1,
            subsample=0.9, objective="multi:softmax", n_jobs=2,
        )
        clf.fit(X, le.transform(y))
        return _LabeledClassifier(clf, le)
    except Exception as exc:
        print(f"[train_router] XGBoost unavailable ({exc}); using sklearn")
        from sklearn.ensemble import GradientBoostingClassifier
        clf = GradientBoostingClassifier()
        clf.fit(X, y)
        return clf   # predicts strategy strings directly


class _LabeledClassifier:
    """Wrap an integer-label classifier so .predict returns strategy strings."""
    def __init__(self, clf, label_encoder):
        self.clf = clf
        self.le  = label_encoder

    def predict(self, X):
        import numpy as np
        return self.le.inverse_transform(np.asarray(self.clf.predict(X)))


if __name__ == "__main__":
    main()
