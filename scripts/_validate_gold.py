"""Sanity-check: do the auto-grounded labels yield non-zero Recall end-to-end?
Runs the real retrieval strategies on a few citation + multi-hop entries."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from src.evaluation.benchmark import _retrieve_hybrid, _retrieve_graph
from src.evaluation.metrics import recall_at_k

gold = json.load(open("data/eval/gold_set.json", encoding="utf-8"))
cite = [e for e in gold if e["subset"] == "citation"][:5]
hop  = [e for e in gold if e["subset"] == "multi_hop"][:5]

print("=== CITATION subset → hybrid retrieval (statute lookup) ===", flush=True)
for e in cite:
    docs = _retrieve_hybrid(e["question"], k=10)
    got  = [str(d.metadata.get("doc_id", "")) for d in docs]
    r    = recall_at_k(got, e["expected_doc_ids"], 10)
    hit  = "✅" if r > 0 else "❌"
    print(f"  {hit} recall@10={r:.2f}  cite={e['citation']:20s} expect={e['expected_doc_ids']} got_top3={got[:3]}", flush=True)

print("\n=== MULTI-HOP subset → graph retrieval (citation traversal) ===", flush=True)
for e in hop:
    docs = _retrieve_graph(e["question"], k=10)
    got  = [str(d.metadata.get("doc_id", "")) for d in docs]
    r    = recall_at_k(got, e["expected_doc_ids"], 10)
    hit  = "✅" if r > 0 else "❌"
    print(f"  {hit} recall@10={r:.2f}  anchor={e['anchor_doc_id']} expect={e['expected_doc_ids']} got_top5={got[:5]}", flush=True)
