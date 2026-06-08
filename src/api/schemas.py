"""Pydantic request/response models for the FastAPI service."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

Strategy = Literal["naive", "hybrid", "reranker", "graph", "ppr", "agentic"]
BenchmarkSubset = Literal["topic", "citation", "multi_hop"]


class QueryRequest(BaseModel):
    question: str = Field(..., description="Legal question in Vietnamese")
    strategy: Strategy = Field("hybrid", description="RAG strategy to use")
    k: int = Field(8, ge=1, le=20, description="Number of documents to retrieve and feed to generation")


class SourceDocument(BaseModel):
    doc_id: str
    title: str = ""
    authority: str = ""
    issue_date: str = ""
    chunk_index: int = 0
    excerpt: str = ""


class TraceStep(BaseModel):
    icon: str
    label: str
    detail: str
    latency_ms: float = 0.0


class QueryAnalysisResult(BaseModel):
    """Structured output of the query-understanding component."""
    intent: str = ""
    entities: list[str] = []
    citations: list[str] = []
    temporal: dict | None = None
    rewritten_query: str = ""


# ---------------------------------------------------------------------------
# XAI (Explainability) models
# ---------------------------------------------------------------------------

class NLISentenceDetail(BaseModel):
    """Per-sentence three-way NLI breakdown for faithfulness XAI panel."""
    sentence:       str
    entailment:     float   # probability premise entails sentence
    neutral:        float   # probability no strong relationship
    contradiction:  float   # probability premise contradicts sentence
    passed:         bool    # True if entailment >= SENTENCE_THRESHOLD


class CoVeClaimDetail(BaseModel):
    """Per-claim CoVe verification result for XAI panel."""
    text:           str     # verbatim claim extracted from the answer
    verification_q: str     # question used to retrieve evidence for this claim
    supported:      bool    # True if entailment >= threshold
    status:         str = "not_proven"  # 'supported' | 'contradicted' | 'not_proven'
    entailment:     float
    neutral:        float
    contradiction:  float


class QueryResponse(BaseModel):
    question: str
    strategy: Strategy
    answer: str
    sources: list[SourceDocument]
    latency_ms: float
    trace: list[TraceStep] = []
    analysis: QueryAnalysisResult | None = None
    faithfulness_score: float | None = None  # fraction of sentences NLI-entailed (advisory)
    abstained: bool = False                   # True if answer was replaced by refusal
    decision: str = "answer"                  # gate verdict: 'answer' | 'hedge' | 'abstain'
    gate_reason: str = ""                     # human-readable reason for the gate decision
    draft_answer: str = ""                    # pre-gate answer (shown when withheld/hedged)
    cove_n_unverified: int | None = None      # claims CoVe could not verify (None = skipped)
    cove_revision_made: bool = False          # True if CoVe rewrote the answer

    # ── CoVe three-way aggregates (contradicted ≠ merely unproven) ──────────
    cove_n_contradicted: int | None = None    # claims the docs actively disprove
    cove_n_not_proven:   int | None = None    # claims with no supporting evidence
    cove_support_rate:   float | None = None  # supported / total claims
    cove_avg_entailment: float | None = None  # mean entailment across claims

    # ── XAI fields ──────────────────────────────────────────────────────────
    nli_detail:        list[NLISentenceDetail] = []   # per-sentence NLI scores
    avg_contradiction: float | None            = None  # mean contradiction across sentences
    avg_neutral:       float | None            = None  # mean neutral across sentences
    cove_claims:       list[CoVeClaimDetail]   = []   # per-claim CoVe analysis


class BenchmarkRequest(BaseModel):
    strategies: list[Strategy] = Field(
        default=["naive", "hybrid", "reranker", "graph", "ppr", "agentic"],
        description="Strategies to compare",
    )
    sample_n: int = Field(0, ge=0, description="Gold queries to use (0 = all)")
    recall_k: int = Field(5, ge=1)
    ndcg_k: int = Field(10, ge=1)
    use_ragas: bool = Field(
        False,
        description="Generate LLM answers and run RAGAS metrics (faithfulness, relevancy, context precision)",
    )
    per_type_breakdown: bool = Field(
        False,
        description="Compute separate metric averages per query_type (factual/multi_hop/temporal/reasoning)",
    )
    check_faithfulness: bool = Field(
        False,
        description="Run custom NLI faithfulness gate (mDeBERTa) on generated answers — requires LLM calls",
    )
    labeled_only: bool = Field(
        True,
        description="Only evaluate rows with expected_doc_ids; keeps IR metrics meaningful.",
    )
    subset: BenchmarkSubset | None = Field(
        None,
        description="Restrict evaluation to one gold-set subset.",
    )


class BenchmarkResponse(BaseModel):
    results: dict[str, dict[str, Any]]
    csv_path: str
    selection: dict[str, Any] = {}
    # strategy → query_type → {metric: value} (empty unless per_type_breakdown=True)
    per_type_results: dict[str, dict[str, dict[str, float]]] = {}


class HealthResponse(BaseModel):
    status: str = "ok"
    indexes_ready: bool
