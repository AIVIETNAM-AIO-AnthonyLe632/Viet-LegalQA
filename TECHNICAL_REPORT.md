# An Agentic Retrieval-Augmented Generation System for Vietnamese Legal Question Answering

**System:** `VietLegalQA`

**Date:** 2026-06-10

---

## Abstract

This report describes a Retrieval-Augmented Generation (RAG) system for Vietnamese legal question answering that produces citation-grounded, auditable responses with explicit uncertainty handling. The system integrates six retrieval strategies — dense vector search, hybrid BM25-dense fusion, cross-encoder reranking, graph-based breadth-first traversal, Personalized PageRank, and an intent-routed adaptive strategy — under a common interface, and combines them with a grounded multi-issue reasoner, a Chain-of-Verification (CoVe) critic, and a graduated *answer / hedge / abstain* decision gate. Documents are segmented along Vietnamese legal structure (Điều / Khoản / Điểm) and linked through an 11-relation citation graph to support multi-hop reasoning. On a curated gold evaluation set, the adaptive-routing strategy records the highest ranking quality (nDCG@10 ≈ 0.76, MRR@10 ≈ 0.82, MAP ≈ 0.69) at a mean latency of approximately 530 ms, compared to five single-mechanism baselines. The report describes the system architecture, design decisions, evaluation methodology, and results, and identifies current limitations and directions for further development.

**Keywords:** retrieval-augmented generation, legal NLP, Vietnamese, citation graphs, multi-hop reasoning, abstention, explainability.

---

## 1. Introduction

Legal question answering imposes constraints that general-purpose RAG systems do not address. Answers must be traceable to authoritative text, must respect the *scope* of a provision (a rule applicable to a specific population must not be generalised), and the system must be capable of withholding an answer when the corpus does not contain sufficient evidence. A purely similarity-based retrieval pipeline is insufficient for these requirements: it cannot follow amendment chains across documents, it reduces the precision of exact document-number citations, and it provides no principled mechanism for declining to respond.

This work addresses Vietnamese legal QA, where these challenges are compounded by language-specific tokenisation constraints and a hierarchical document structure (văn bản → chương → điều → khoản → điểm) that carries legal meaning. The system makes the following contributions:

1. **A unified, composable retrieval layer** comprising six strategies that share a common interface, enabling controlled benchmarking and interchangeable substitution across the pipeline.
2. **An intent-routed adaptive strategy** that dispatches each query to the retrieval mechanism most appropriate to its type, with citation-first augmentation and query decomposition for multi-facet questions.
3. **A grounding-and-verification chain** — comprising a structured reasoner, a Chain-of-Verification critic, and a graduated decision gate — that produces citation-backed answers and surfaces unsupported claims rather than presenting them as verified facts.
4. **An evaluation harness** reporting standard information-retrieval metrics and generation-quality metrics over a curated gold evaluation set.

The design principle underlying this system is to constrain generation structurally: retrieval provides factual grounding, the reasoner adds structure without introducing new facts, and verification determines whether and how to present the answer.

---

## 2. System Overview

The pipeline comprises six stages, each producing an auditable trace step (label, detail, latency) so that every response carries a complete execution log.

```
User question
   │
   ▼
(1) Query Understanding     intent · citations · temporal · entities · rewrite
   │
   ▼
(2) Retrieval Strategy      naive · hybrid · reranker · graph · ppr · agentic
   │
   ▼
(3) Parent-Document Expansion   chunk → full Điều (article-level context)
   │
   ▼
(4) Grounded Reasoner       decompose → reason per sub-issue → (iterative gap retrieval)
   │
   ▼
(5) Chain-of-Verification   claim decomposition → evidence selection → LLM judgment → annotation
   │
   ▼
(6) Answer Gate             answer / hedge / abstain
   │
   ▼
Citation-backed response    answer · sources · trace · explainability panels
```

**Implemented components.** Dense embeddings are produced by `google/embeddinggemma-300m` served through an OpenAI-compatible endpoint and stored in ChromaDB (cosine similarity). Sparse retrieval uses a BM25 index. Cross-document relations are stored in a NetworkX directed citation graph. Candidate re-scoring uses the `BAAI/bge-reranker-v2-m3` cross-encoder. Generation uses a provider-configurable large language model (default `gpt-4.1`; OpenAI, OpenRouter, vLLM, and Gemini backends are supported). The API is served with FastAPI and the user interface with Gradio; both components are containerised.

---

## 3. Data and Indexing

### 3.1 Corpus

The corpus is drawn from the Hugging Face dataset `th1nhng0/vietnamese-legal-documents`, which comprises three views: document content (HTML body), document metadata, and cross-document relationships. Metadata is normalised to a consistent schema encompassing document identifier, title, document type, issuing authority, issue and effective dates, expiry date, sector, and legal-validity status.

### 3.2 Ingestion Pipeline

Ingestion is implemented as six resumable stages — *load → clean → chunk → vector-index → sparse-index → graph-build* — each producing a JSON-Lines artefact. The vector-index stage supports per-segment checkpointing so that interrupted runs resume from the last completed segment without re-embedding.

**Structure-aware chunking.** Rather than fixed-length token windows, documents are split using a recursive splitter (approximately 1,000 characters, 200-character overlap) whose separator sequence prioritises Vietnamese legal boundaries (`Điều`, `Khoản`, `Điểm`). This preserves the article as the natural unit of legal meaning and enables the parent-document expansion described in §5.5.

### 3.3 Citation Graph

The relationship view is compiled into a directed graph in which nodes represent documents and edges represent typed legal relations. The implementation recognises eleven canonical Vietnamese relation types (e.g. *amends*, *is amended by*, *references*, *supplements*, *is the basis for*, *expires / causes expiry*, *guides / details*). Relation types are assigned importance weights — amendment and expiry links carry the highest weights, generic references the lowest — and these weights serve as the common source of truth for both graph-traversal strategies. The graph comprises approximately 178,000 nodes and 897,000 edges.

---

## 4. Query Understanding

Query understanding combines deterministic extraction with a single structured model call, balancing traceability against flexibility:

- **Deterministic extraction (regular expressions).** Structural references (`Điều 5`, `Khoản 2`, `Điểm a`), full document numbers (`100/2019/NĐ-CP`), document-type-plus-year mentions, dates and years, and temporal-constraint keywords (e.g. *còn hiệu lực*, *hết hiệu lực*, *sau năm*) are extracted by rule. These signals require no model inference, are computationally inexpensive, and are fully traceable — properties important for legal provenance.
- **Structured generation.** A single model call classifies the query intent into one of {*factual*, *multi-hop*, *temporal*, *reasoning*}, extracts legal entities, and rewrites the query for retrieval, using the regex-derived citations and temporal cues as input hints.
- **Graceful degradation.** If the model call fails, a rule-based intent classifier maintains pipeline operation.

A deliberate separation is maintained between retrieval and generation: **retrieval uses the rewritten query** (to improve recall), while **answer generation uses the original user question** (to preserve the user's stated intent).

---

## 5. Retrieval

All six strategies expose the identical signature `(store, query, k) → documents`, enabling interchangeable substitution across the router, the benchmark harness, query decomposition, and the reasoner's iterative retrieval loop.

### 5.1 Baseline Strategies

| Strategy | Mechanism |
|---|---|
| **Naive** | Dense vector search only. |
| **Hybrid** | BM25 and dense candidate lists fused by Reciprocal Rank Fusion (RRF). |
| **Reranker** | A wide hybrid candidate pool re-scored by the cross-encoder, then truncated to *k*. |
| **Graph (BFS)** | Dense seeds expanded by 2-hop breadth-first traversal of the citation graph. |
| **PPR** | Dense seeds propagated through the weighted citation graph by Personalized PageRank. |

**Dense retrieval (the *naive* baseline).** The simplest strategy embeds the query with the same model used to index the corpus (`google/embeddinggemma-300m`) and returns the top-*k* chunks by cosine similarity in ChromaDB. Operating purely in the embedding space, it captures semantic and paraphrastic relatedness — a query and a relevant provision need not share surface vocabulary — but it has a complementary weakness: tokens that carry little semantic content, in particular exact document numbers (*số hiệu*) such as `100/2019/NĐ-CP`, are poorly distinguished by dense similarity. This strategy serves as the lower-bound baseline against which the remaining methods are compared.

**Hybrid retrieval.** Hybrid retrieval pairs the dense retriever with a sparse BM25 retriever so that the two compensate for each other: BM25 matches exact terms and citations that dense search dilutes, while dense search recovers semantically related passages that share no keywords. The two ranked candidate lists are combined by **Reciprocal Rank Fusion (RRF)**, in which each document receives a score of `1 / (k + rank + 1)` from each list (with the constant `k = 60`); these contributions are summed and the documents re-ranked. Because RRF aggregates *rank positions* rather than the retrievers' raw scores, it sidesteps the problem that BM25 and cosine similarity live on incomparable scales and require no score normalisation. The width of each candidate pool is centralised in configuration; preliminary evaluation indicated that wider pools admitted more noise, and the widths were reduced accordingly.

**Cross-encoder reranking.** Hybrid retrieval favours recall but orders documents only by their fused rank, which does not always reflect fine-grained relevance. The reranking strategy adds a precision stage on top: a wider hybrid candidate pool is re-scored by a cross-encoder (`BAAI/bge-reranker-v2-m3`) that jointly encodes the query and each candidate and emits a direct relevance score, after which the list is truncated to the top *k*. Unlike the bi-encoder used for dense retrieval — which embeds query and document independently — the cross-encoder attends to both texts together and is therefore more discriminating, at the cost of being applicable only to a small candidate set rather than the whole corpus. Each retained document keeps its relevance score (`rerank_score`), which downstream stages reuse for retrieval-confidence estimation (§6.3), scope-aware reordering (§5.4), and verification evidence selection (§6.2) rather than recomputing it.

**Graph traversal versus diffusion.** Both graph-based strategies begin from the same dense-retrieval seeds and follow only the canonical relation types, but they differ in *how* they value the documents reached through the citation graph. Breadth-first traversal is purely structural: every document within two hops of a seed is treated as an equally valid candidate. This is simple but indiscriminate, and the set of reachable nodes expands quickly on a graph of this size. To keep the search tractable, the traversal frontier is therefore truncated by a fixed rule — documents are ordered first by the weight of the relation that reached them and then by their identifier — which bounds the cost of each hop and, because the ordering is fully determined, also makes the results reproducible across runs.

Personalized PageRank takes a graded rather than all-or-nothing view. Instead of asking merely whether a document is reachable, it lets a relevance signal flow outward from the seeds and accumulate at each document in proportion to how strongly that document is connected back to them. A document that is directly cited by, or directly amends, a seed therefore receives more weight than one linked only through a long chain of intermediaries. This graded ranking matches how legal references actually behave: a provision that directly amends or cites the text in question is usually more pertinent than one several steps removed. Two implementation choices keep this affordable: the relation-filtered subgraph is computed once and reused for each relation-type set, and every returned document keeps its PageRank score so that later stages can reuse it without recomputation.

### 5.2 The Adaptive-Routing (Agentic) Strategy

> **Terminology note.** The label "agentic" is retained as the code and configuration key for consistency, but the retrieval component is more precisely an **adaptive retrieval router**: it maps an intent to a fixed strategy and executes it, without the observe–act–re-observe loop that characterises an agent. The system's genuinely agentic behaviour resides in the reasoner's **iterative gap-retrieval loop** (§6.1), which decides at run time whether additional retrieval is necessary. The term *adaptive retrieval routing* is therefore used to describe this component; the strategy name is preserved only to match the implementation identifiers.

The adaptive-routing strategy routes each query according to its analysed intent, with two refinements not expressible by single-mechanism strategies:

- **Compound override.** A multi-facet question (detected by the presence of multiple question marks, conjunctions in sufficiently long queries, or three or more distinct entities) is routed through query decomposition (§5.3) so that each facet receives focused retrieval, rather than producing a single mixed result.
- **Citation-first augmentation.** When the query contains a specific document number, an exact sparse lookup is prepended ahead of the intent-based results, because dense similarity search reduces the retrieval score of exact citations while BM25-based sparse matching captures them precisely.

| Intent | Routing |
|---|---|
| Multi-hop (non-compound) | Personalized PageRank over the citation chain, with breadth-first traversal as a fallback when too few documents are returned. |
| Temporal | Hybrid over-fetch followed by a status/date post-filter with a non-empty fallback. |
| Factual / reasoning | Adaptive retrieval (dense for conceptual queries, hybrid when a document number is present) → reranking → scope/authority reordering; decomposed first if the query is compound. |

### 5.3 Query Decomposition

A compound query is decomposed (via a model call) into at most three atomic sub-questions, each retaining its own citations, dates, and parties. Each sub-question is retrieved independently and the results are merged using a **round-robin** scheme, ensuring that every sub-topic is represented in the top-*k* result set rather than allowing one facet to dominate. The procedure degrades gracefully: any failure at the decomposition step falls back to a single standard retrieval. Query decomposition is the retrieval-side analogue of claim decomposition in verification (§6.2).

### 5.4 Scope- and Authority-Aware Reordering

To enforce legal scope, a query-aware adjustment is applied to reranker scores: a document targeting a special population (e.g. armed forces) is demoted for a general-population query, and documents from general national authorities receive a mild ranking preference — subject to the condition that the query does not itself concern the relevant special population. The adjustment is intentionally small in magnitude, intended to reorder near-tied documents without overriding clearly more relevant candidates.

### 5.5 Parent-Document Expansion

After retrieval, regardless of strategy, each retrieved chunk is expanded to the full text of its parent article. The procedure fetches sibling chunks from the same document (with caching), scans backward to the enclosing article header and forward to the next header, merges the resulting span (subject to a length bound), and deduplicates so that multiple chunks from the same article yield a single article-level context. Chunks that do not belong to a named article (preambles, signature blocks) pass through unchanged. This step restores the legal context that fine-grained chunk retrieval omits.

---

## 6. Generation and Verification

### 6.1 Grounded Reasoner

Atomic factual questions are handled by a single-pass generation step. Compound or reasoning questions are handled by a structured reasoner that: (i) decomposes the question into legal sub-issues; (ii) reasons each sub-issue **using only the retrieved evidence** — identifying the applicable provision and its citation, applying it to the stated facts, and drawing a conclusion — and explicitly records when the evidence does not cover a sub-issue rather than generating an unsupported rule; and (iii) optionally executes an **iterative gap-retrieval loop**: if the draft answer signals an uncovered sub-issue, targeted retrieval queries are generated, additional evidence is retrieved and merged with the existing pool, and the reasoner re-processes the enlarged evidence set, bounded to a defined number of additional retrieval steps. The reasoner enforces legal scope (a provision applicable to a special population governs only that population) and degrades to single-pass generation on any internal failure.

### 6.2 Chain-of-Verification

The generated answer is evaluated by a Chain-of-Verification procedure. The answer is decomposed into a set of factual claims, each paired with a self-contained verification question. For each claim, the cross-encoder reranker selects the most relevant retrieved evidence, and the LLM judges whether that evidence *supports*, *contradicts*, or leaves the claim *not proven*. Deictic references in generated verification questions (e.g. "this decree", "said regulation") are replaced with their named antecedents prior to the evidence-selection step, so that under-specified queries do not retrieve an incorrect provision. No NLI cross-encoder is used at this stage — a previous design employed `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` for claim classification; this component has been removed (see §9). By default, the procedure operates in **annotate-only** mode: the answer text is preserved verbatim, and a verification note is appended listing claims for which no supporting evidence was found and any claims that appear to conflict with the retrieved documents. Automatic rewriting is not performed by default, as a rewrite driven by an imperfect grounding signal risks producing a hedged response from an otherwise correct answer; unsupported claims are therefore flagged for the reader rather than silently removed.

### 6.3 Answer Gate

A graduated decision function determines how the answer is presented, replacing an earlier design that applied two independent hard vetoes and produced excessive refusals:

- **Retrieval-confidence rejection.** If the relevance score of the highest-ranked retrieved document (the cross-encoder score, normalised to [0, 1]) falls below a defined threshold *and* no claim was verified as supported, the system **abstains**. A low retrieval-confidence score indicates that the corpus does not contain a relevant document and constitutes a more reliable refusal signal than claim-level contradiction alone.
- **Evidence-coverage gate.** Claim-level support and contradiction assess only the claims the answer made; they do not detect a *required* provision that was never retrieved (missing evidence is distinct from contradictory evidence). The structured reasoner records evidence coverage per sub-issue — explicitly noting when a sub-issue has no retrieved basis — and the gate consumes this signal: any uncovered sub-issue caps the decision at **hedge** even when all stated claims are well-supported, and a question for which *all* sub-issues are uncovered with weak claim support is **abstained**. This provides an explicit required-evidence concept rather than treating a partially-answered question as complete.
- **Sufficient support → answer.** If the supported-claim rate meets or exceeds the defined threshold and no sub-issue is uncovered, the answer is returned without modification.
- **Otherwise → hedge.** The annotated answer is returned together with a low-confidence notice, since a flagged, partially-grounded answer provides more information to the user than a refusal to respond.

Decision thresholds are defined as explicit, cost-sensitive operating points. For legal question answering, presenting an incorrect answer is considered a more serious failure than withholding a correct one. The current thresholds are heuristic and have not been empirically calibrated against labelled outcomes (see §9).

### 6.4 Explainability

Each response returns, in addition to the answer, five structured panels: **(1) Sources** — cited documents with identifier, title, issuing authority, effective date, and the retrieved excerpt; **(2) Execution trace** — every pipeline step labelled with type, detail, and wall-clock latency; **(3) Query analysis** — detected intent, extracted document citations, temporal signals, entities, and the rewritten retrieval query; **(4) CoVe claim verification** — per-claim text, the corresponding verification question, the LLM verdict (supported / not proven / contradicted), and the evidence excerpt used for judgment, together with the gate decision and its reason; **(5) Retrieved documents** — the full expanded article-level context passed to the generator, annotated with document metadata and reranker scores. These outputs are produced as an integral part of pipeline execution rather than reconstructed after the fact.

---

## 7. Experimental Setup

### 7.1 Protocol

Each strategy is evaluated over a curated gold evaluation set restricted to entries with verified relevance labels. Unlabelled or under-review entries are excluded, as including them would introduce systematic downward bias in information-retrieval averages. Retrieval latency is measured end to end.

### 7.2 Metrics

- **Retrieval quality:** Recall@*k*, nDCG@*k*, MRR@*k*, Precision@*k*, and Mean Average Precision (MAP).
- **Efficiency:** mean wall-clock latency per query.
- **Generation quality (optional runs):** a cross-encoder grounding score, RAGAS metrics (faithfulness, response relevancy, context precision), and an LLM-as-judge answer-correctness score evaluated against curated reference answers using a three-point rubric (0 / 0.5 / 1).
- **Intent-classification accuracy.** Because intent routing precedes every downstream module, an incorrect intent prediction silently degrades retrieval, reasoning, and evaluation results. Intent classification was previously unmeasured; the evaluation now scores the classifier's predicted intent against the gold `query_type` label, reporting accuracy, per-class precision and recall, and a confusion matrix for both the model-based and rule-based classifiers (`scripts/run_benchmark.py --intent-accuracy`).

### 7.3 Benchmark Coverage Limitation

The labelled gold set contains no temporal queries; its `query_type` values are restricted to *factual*, *multi-hop*, and *reasoning*. The temporal routing path and its date/status post-filter are therefore **not exercised** by the evaluation reported in Table 1. No conclusions regarding temporal retrieval quality should be drawn from the aggregate results.

---

## 8. Results

Table 1 reports retrieval performance for each strategy over the labelled gold set.

**Table 1.** Retrieval performance by strategy (best value per column in **bold**).

| Strategy | Recall@5 | nDCG@10 | MRR@10 | Precision@5 | MAP | Latency (ms) |
|---|---|---|---|---|---|---|
| Naive | **0.832** | 0.690 | 0.635 | **0.426** | 0.619 | 310 |
| Hybrid | 0.413 | 0.448 | 0.334 | 0.168 | 0.331 | 2,849 |
| Reranker | 0.575 | 0.558 | 0.508 | 0.252 | 0.448 | 1,230 |
| Graph (BFS) | 0.476 | 0.474 | 0.575 | 0.245 | 0.417 | 7,476 |
| PPR | 0.486 | 0.496 | 0.613 | 0.232 | 0.448 | 6,055 |
| **Agentic** | 0.731 | **0.764** | **0.820** | 0.329 | **0.689** | 532 |

**Observations.**

1. The adaptive-routing (agentic) strategy records the highest values on nDCG@10, MRR@10, and MAP, at a mean latency of approximately 530 ms. These ranking metrics reflect the placement of relevant documents near the top of the retrieved list, which is consequential because downstream reranking and generation consume only the leading documents. **Attribution of this performance difference to specific components is deferred to the ablation study (§8.1)**, as the aggregate result does not separate the contribution of intent routing from those of reranking and scope reordering.

2. The naive strategy records the highest Recall@5 and Precision@5 but materially lower ranking metrics (MRR@10, nDCG@10). Dense vector search recovers relevant documents but orders them less precisely. Because the dominant factual/reasoning path in the adaptive strategy reduces to *naive candidate retrieval → cross-encoder reranking → scope reordering*, the cross-encoder reranker is the most probable primary driver of the observed ranking improvement. The ablation study is designed to test this hypothesis directly.

3. The graph-based (BFS) and Personalized PageRank strategies incur the highest latencies, as citation-graph traversal dominates execution time. Their MRR values are competitive on genuine multi-hop and citation-chain queries, but their aggregate ranking on the mixed gold set is not clearly superior to the faster strategies. This motivates routing these strategies only when the detected query intent warrants graph-based retrieval.

These results reflect retrieval performance on the current labelled gold set. Per-query-type breakdowns and answer-quality metrics require the generation-enabled evaluation configuration, which has not been executed in the current evaluation environment.

### 8.1 Component Ablation (Planned Protocol)

To attribute the observed performance difference to specific components rather than treating it as an aggregate gain, `scripts/ablation.py` re-runs the benchmark with one component disabled at a time, holding the gold set, metrics, and evaluation harness fixed. Each ablation variant is constructed from the same primitives as the full adaptive-routing strategy, so metric deltas are directly comparable to Table 1:

| Variant | Component disabled |
|---|---|
| `abl_full` | Full adaptive-routing strategy — LLM routing, citation-first augmentation, reranking, scope reordering, query decomposition. |
| `abl_no_rerank` | Cross-encoder reranking removed. |
| `abl_no_scope` | Scope/authority reordering removed. |
| `abl_no_routing` | All queries routed through the factual/adaptive path; LLM-based intent routing bypassed. |
| `abl_no_decomp` | Query decomposition for compound queries disabled. |
| `abl_no_citation` | Citation-first BM25 augmentation removed. |

The marginal contribution of each component is measured as its variant's metric delta relative to `abl_full`; a delta near zero indicates that the component does not produce a measurable improvement on this evaluation set. Numerical results will be reported upon completion of a run in an environment with the index and models available. The same script accepts generation-quality flags (`--judge-correctness`, `--ragas`) to extend the ablation from retrieval ranking to end-to-end answer quality.

---

## 9. Discussion, Limitations, and Future Work

**Discussion.** The results are consistent with the central design motivation: no single retrieval mechanism performs uniformly across query types, and an intent-routed combination achieves higher ranking quality than each individual baseline while incurring substantially lower latency than uniform graph traversal. Constraining answer generation to retrieved evidence and exposing the verification status of individual claims provides a degree of answer traceability appropriate to the legal domain.

**Limitations.**

- **Uncalibrated decision thresholds.** The operating points for the answer gate, evidence-coverage gate, and scope-reordering adjustment are defined heuristically and have not been calibrated against labelled outcomes. Calibration using a cost-weighted analysis on a labelled (question, expected-decision) set is required before the thresholds can be considered reliable.

- **Intent classification as a single point of failure.** All downstream stages depend on the predicted intent. A misclassification re-routes retrieval and reasoning to an inappropriate path. The downstream propagation of this error is partially contained — the *factual* and *reasoning* intents share a retrieval path, and the compound override bypasses intent classification entirely — but intent classification remains the most consequential upstream decision in the pipeline. It is now measured directly (§7.2) rather than assumed to be correct.

- **Gold-set coverage.** A portion of the gold evaluation set remains unlabelled or under review; only labelled entries are included in the reported evaluation. As noted in §7.3, the gold set contains no temporal queries, so the temporal routing path and its associated post-filter are currently unevaluated.

- **Absence of version-aware retrieval.** Temporal handling is implemented as a date/status post-filter over the current corpus state. It does not retrieve the version of a provision that was in force at a specified past date. Queries of the form "what did Điều 8 specify in 2018?" require version-history retrieval, which the current architecture does not support. Temporal functionality is explicitly scoped to validity-status and date filtering.

- **Graph strategy cost and unconfirmed marginal value.** The citation-graph strategies are substantially slower than dense or adaptive retrieval. On the mixed gold set, their aggregate ranking quality is not demonstrably superior to faster alternatives. Their contribution to retrieval quality should be evaluated separately per query type before graph traversal is used by default.

- **Graph learning model descoped.** A heterogeneous graph model (HGT) was prototyped in a notebook environment but is not integrated into the retrieval pipeline. It is treated as out of scope for the current system version.

- **Removal of NLI-based grounding.** Two NLI components have been removed from the pipeline. *(1) Sentence-level faithfulness checker* (`faithfulness.py`): this module scored every output sentence against the retrieved evidence and surfaced per-sentence entailment, neutral, and contradiction scores in a dedicated interface panel. It was removed on the grounds that the signal was partially redundant with CoVe claim-level annotations, the mDeBERTa cross-encoder was loaded twice incurring duplicate model-load cost, and the per-sentence display did not support user action beyond what CoVe annotations already provide. *(2) CoVe NLI cross-encoder* (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`): this model classified each claim as entailed, neutral, or contradicted by the reranker-selected evidence. It was removed to eliminate the cross-encoder model-load dependency from the verification stage. Claim verdicts are now produced by LLM judgment. The associated trade-off is that LLM-based grounding is less calibrated than a dedicated NLI classifier — it is susceptible to hallucinated support assessments and does not produce explicit probability scores — but it avoids the model-load overhead and the observed tendency of mDeBERTa to over-predict contradiction on Vietnamese legal text.

**Future Work.**

1. Execute the component ablation (§8.1) and report metric deltas, attributing the observed performance differences to specific pipeline components; extend the ablation to answer-quality metrics using the generation-quality flags.
2. Calibrate the answer gate and evidence-coverage thresholds using a labelled (answer, expected-decision) set and a cost-weighted operating-point analysis.
3. Improve per-claim evidence selection so that the verification signal is sufficiently reliable to drive automatic abstention.
4. Expand and complete the gold evaluation set, including temporal queries, and report per-query-type, intent-accuracy, and answer-correctness results alongside retrieval metrics.
5. Evaluate the graph-based strategies per query type and determine whether to integrate the prototyped graph learning model into retrieval.

---

## 10. Conclusion

This report presented a RAG system for Vietnamese legal question answering that combines six interchangeable retrieval strategies with structure-aware chunking, a citation graph, a grounded multi-issue reasoner, a Chain-of-Verification critic, and a graduated answer/hedge/abstain gate. The system produces auditable responses — every answer carries a full execution trace and per-claim verification results — and incorporates an explicit abstention mechanism for queries that lack sufficient evidentiary support in the corpus. Among the six evaluated strategies, the adaptive-routing strategy records the highest values on nDCG@10, MRR@10, and MAP at a mean latency of approximately 530 ms. Isolating the contribution of individual components — intent routing, cross-encoder reranking, and scope reordering — to this aggregate result is the subject of the planned ablation study (§8.1) and is not asserted from the current evidence.

---

## Appendix A. Configuration Summary

| Component | Setting |
|---|---|
| Dense embeddings | `google/embeddinggemma-300m` (OpenAI-compatible endpoint) |
| Vector store | ChromaDB, cosine distance |
| Sparse index | BM25 |
| Citation graph | NetworkX directed graph, 11 weighted relation types |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder |
| Generation LLM | `gpt-4.1` (provider-configurable: OpenAI / OpenRouter / vLLM / Gemini) |
| Chunking | ≈1,000 characters, 200-character overlap, Vietnamese legal separators |
| Retrieval depth | Configurable top-*k*; RRF constant = 60 |
| Serving | FastAPI (API) + Gradio (UI), containerised |

*Note: The system documentation file (`ARCHITECTURE.md`) predates the current implementation and references a different technology stack (Neo4j, FAISS/Qdrant, BGE-M3 embeddings, Qwen-family LLMs). The configuration table above reflects the implemented system and supersedes that document.*
