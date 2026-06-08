from __future__ import annotations
import time, sys, json, requests

BASE = "http://localhost:8001"
Q = "Người dân có được quyền từ chối đóng thuế thu nhập cá nhân không?"

# wait briefly for health
up = False
for _ in range(18):
    try:
        r = requests.get(f"{BASE}/health", timeout=5)
        if r.status_code == 200 and r.json().get("indexes_ready"):
            up = True; break
        print(f"[wait] health={r.status_code}", flush=True)
    except Exception as e:
        print(f"[wait] {type(e).__name__}", flush=True)
    time.sleep(10)

if not up:
    print("API not healthy — cannot run."); sys.exit(0)

t0 = time.time()
r = requests.post(f"{BASE}/query", json={"question": Q, "strategy": "agentic", "k": 8}, timeout=480)
dt = time.time() - t0
d = r.json()
if "detail" in d or "error" in d:
    print("ERROR:", d.get("detail") or d.get("error")); sys.exit(0)

print(f"\n=== Q: {Q}  ({dt:.1f}s) ===")
print(f"decision = {d.get('decision')!r} | reason = {d.get('gate_reason')!r}")
print(f"faith(adv)={d.get('faithfulness_score')} support={d.get('cove_support_rate')} "
      f"contra={d.get('cove_n_contradicted')} not_proven={d.get('cove_n_not_proven')}")

print("\n=== retrieved sources (the premise pool) ===")
seen = set()
for s in d.get("sources", []):
    k = s.get("doc_id")
    if k in seen: continue
    seen.add(k)
    print(f"  doc {k}: {(s.get('title') or '')[:65]}")

print("\n=== CoVe claims (status | e / n / c) ===")
for c in d.get("cove_claims", []):
    print(f"  [{c.get('status')}]  e={c.get('entailment')} n={c.get('neutral')} c={c.get('contradiction')}")
    print(f"      CLAIM   : {(c.get('text') or '')[:95]}")
    print(f"      VERIFY_Q: {(c.get('verification_q') or '')[:95]}")

print("\n=== ANSWER ===")
print((d.get("answer") or "")[:700])
