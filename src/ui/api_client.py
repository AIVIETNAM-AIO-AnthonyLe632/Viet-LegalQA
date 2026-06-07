"""HTTP client wrapping the FastAPI backend endpoints."""
from __future__ import annotations

import os
import requests

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8001").rstrip("/")

# ---------------------------------------------------------------------------
# Strategy-aware timeouts
# ---------------------------------------------------------------------------
# naive / hybrid / reranker are fast (dense/BM25 only, no graph work).
# graph / ppr / agentic chain: graph traversal → up to k parent-expansion
# Chroma lookups → LLM generation with wide context → CoVe (2 LLM calls +
# N NLI checks) → faithfulness NLI.  With k=20 this can exceed 6 minutes.
#
# Base seconds per strategy:
_TIMEOUT_BY_STRATEGY: dict[str, int] = {
    "naive":    120,   # dense only — fast
    "hybrid":   150,   # BM25 + dense + RRF
    "reranker": 200,   # hybrid + CrossEncoder reranker
    "graph":    480,   # graph BFS + parent expansion + CoVe + NLI
    "ppr":      480,   # PageRank + parent expansion + CoVe + NLI
    "agentic":  480,   # intent routing → may hit graph/reranker path
}
_DEFAULT_TIMEOUT = 300   # fallback for unknown strategies
_DEFAULT_K       = 5     # k at which the base timeout was calibrated


def _query_timeout(strategy: str, k: int) -> int:
    """Return HTTP timeout (seconds) scaled by strategy and k."""
    base  = _TIMEOUT_BY_STRATEGY.get(strategy, _DEFAULT_TIMEOUT)
    # +60 s for each additional 5 docs above the default k=5
    extra = max(0, (k - _DEFAULT_K) // 5) * 60
    return base + extra


def health() -> dict:
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        return {"status": "error", "indexes_ready": False, "detail": "API unreachable — is the server running?"}
    except requests.Timeout:
        return {"status": "error", "indexes_ready": False, "detail": "API is starting up, please wait…"}
    except Exception as e:
        return {"status": "error", "indexes_ready": False, "detail": str(e)}


def query(question: str, strategy: str, k: int) -> dict:
    timeout = _query_timeout(strategy, k)
    try:
        r = requests.post(
            f"{BASE_URL}/query",
            json={"question": question, "strategy": strategy, "k": k},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = _error_detail(e)
        return {"error": detail}
    except requests.Timeout:
        return {
            "error": (
                f"Request timed out after {timeout} s. "
                f"Strategy '{strategy}' with k={k} is compute-heavy — "
                "try reducing k or switching to 'hybrid'/'reranker'."
            )
        }
    except requests.ConnectionError:
        return {"error": "Cannot reach API. Is the FastAPI server running?"}
    except Exception as e:
        return {"error": str(e)}


def run_benchmark(
    strategies:         list[str],
    sample_n:           int,
    recall_k:           int,
    ndcg_k:             int,
    use_ragas:          bool = False,
    per_type_breakdown: bool = False,
    check_faithfulness: bool = False,
) -> dict:
    try:
        r = requests.post(
            f"{BASE_URL}/benchmark",
            json={
                "strategies":          strategies,
                "sample_n":            sample_n,
                "recall_k":            recall_k,
                "ndcg_k":              ndcg_k,
                "use_ragas":           use_ragas,
                "per_type_breakdown":  per_type_breakdown,
                "check_faithfulness":  check_faithfulness,
            },
            timeout=600,
        )
        r.raise_for_status()
        return r.json()
    except requests.HTTPError as e:
        detail = _error_detail(e)
        return {"error": detail}
    except requests.ConnectionError:
        return {"error": "Cannot reach API. Is the FastAPI server running?"}
    except Exception as e:
        return {"error": str(e)}


def _error_detail(e: requests.HTTPError) -> str:
    """Extract FastAPI's JSON detail from non-2xx responses.

    requests.Response is falsey for 4xx/5xx statuses, so use an explicit
    None check or the UI will hide the backend's useful error message.
    """
    response = e.response
    if response is None:
        return str(e)
    try:
        payload = response.json()
    except ValueError:
        return response.text or str(e)
    return payload.get("detail", str(e)) if isinstance(payload, dict) else str(e)
