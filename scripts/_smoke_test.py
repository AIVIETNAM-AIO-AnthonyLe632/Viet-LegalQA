"""Wait for the API to be healthy, then run a battery of questions and report
the new gate behavior (decision / reason / support / contradictions)."""
from __future__ import annotations
import time, sys, json
import requests

BASE = "http://localhost:8001"
DEADLINE = time.time() + 180   # wait up to 3 min for the API to come up

QUESTIONS = [
    "Điều kiện có hiệu lực của giao dịch dân sự là gì?",
    "Số giờ làm việc tối đa trong một tuần được quy định như thế nào?",
    "Các loại hình doanh nghiệp theo Luật Doanh nghiệp 2020 gồm những gì?",
]

# ── wait for health ─────────────────────────────────────────────────────────
up = False
while time.time() < DEADLINE:
    try:
        r = requests.get(f"{BASE}/health", timeout=5)
        if r.status_code == 200 and r.json().get("indexes_ready"):
            up = True
            break
        print(f"[wait] health={r.status_code} {r.text[:80]}", flush=True)
    except Exception as e:
        print(f"[wait] not up yet: {type(e).__name__}", flush=True)
    time.sleep(10)

if not up:
    print("\nAPI never became healthy within 3 min — environment not serving "
          "(memory-starved / still loading). Cannot run the smoke test.")
    sys.exit(0)

print("\n=== API healthy — running questions (agentic, k=8) ===\n", flush=True)
for q in QUESTIONS:
    try:
        t0 = time.time()
        r = requests.post(f"{BASE}/query",
                          json={"question": q, "strategy": "agentic", "k": 8},
                          timeout=480)
        dt = time.time() - t0
        d = r.json()
        if "detail" in d or "error" in d:
            print(f"Q: {q[:55]}\n  ERROR: {d.get('detail') or d.get('error')}\n", flush=True)
            continue
        print(f"Q: {q[:60]}", flush=True)
        print(f"  decision = {d.get('decision')!r}  | reason = {d.get('gate_reason')!r}", flush=True)
        print(f"  abstained={d.get('abstained')}  faith(adv)={d.get('faithfulness_score')}  "
              f"cove_support={d.get('cove_support_rate')}  contradicted={d.get('cove_n_contradicted')}  "
              f"not_proven={d.get('cove_n_not_proven')}", flush=True)
        print(f"  new-gate-fields-present = {all(k in d for k in ('decision','gate_reason','draft_answer'))}", flush=True)
        print(f"  latency = {dt:.1f}s  | answer[:140] = {(d.get('answer') or '')[:140]!r}\n", flush=True)
    except Exception as e:
        print(f"Q: {q[:55]}\n  REQUEST FAILED: {type(e).__name__}: {e}\n", flush=True)

print("=== smoke test done ===")
