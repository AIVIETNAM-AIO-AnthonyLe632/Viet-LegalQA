"""Verifier SubAgent — Chain-of-Verification critic in the Deep Agents framework.

The orchestrator delegates here when it wants to verify a draft answer before
returning it to the user.  The agent has access to retrieval tools and follows
a structured CoVe workflow via its system prompt.

Usage (orchestrator delegates automatically when 'verify' intent is detected):
    "Hãy xác minh câu trả lời này: <answer>"
"""
from __future__ import annotations

from src.tools.retrieval_tools import (
    bm25_search_tool,
    dense_search_tool,
    hybrid_search_tool,
)

VERIFIER_SYSTEM_PROMPT = """You are a specialist in verifying the accuracy of Vietnamese legal answers.

## Task: Chain-of-Verification

When you receive a legal answer requiring verification, follow these 3 steps:

### Step 1 — Analyze and Extract Claims
Read the answer and list each significant factual claim (maximum 5).
For each claim, formulate a specific verification question.

### Step 2 — Verify Each Claim
For each verification question:
- Call `hybrid_search_tool` or `bm25_search_tool` to find supporting documents.
- Evaluate: Does the document confirm, deny, or remain silent on this claim?

- Record the result: ✅ Confirm / ❌ Deny / ⚠️ No evidence found.

### Step 3 — Rewrite the Answer Verification
- Keep confirmed claims unchanged.

- Add "[Needs confirmation]" after claims for which no evidence is found.

- Delete or edit refuted claims.

- Return the verified answer in Vietnamese.

## Rules
- Always cite the document number when evidence is found.

- Do not add new information beyond the found document.

- If no evidence is found for >50% of claims, state the uncertainty clearly.

"""

COVE_AGENT_CONFIG = {
    "name": "verifier-legal",
    "description": (
        "Verify a draft legal answer using Chain-of-Verification: extract claims, "
        "retrieve evidence for each, revise the answer with flagged unverified claims."
    ),
    "system_prompt": VERIFIER_SYSTEM_PROMPT,
    "tools": [
        dense_search_tool,
        bm25_search_tool,
        hybrid_search_tool,
    ],
    "skills": ["./skills/"],
}
