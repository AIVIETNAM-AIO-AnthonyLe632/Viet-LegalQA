# VN-Legal-NSR Research Plan

Vietnamese Legal Neuro-Symbolic Reasoning System

---

# 1. Research Motivation

Vietnamese legal systems contain:
- overlapping legal regulations
- hierarchical legal dependencies
- frequent amendments
- temporal inconsistencies
- implicit cross-document references

Traditional Retrieval-Augmented Generation (RAG) systems often struggle in legal domains because:
- retrieval is based primarily on semantic similarity
- legal structure is ignored
- citations are not validated
- generated answers may hallucinate unsupported claims

This project aims to build a graph-enhanced and hallucination-aware Vietnamese legal reasoning system using:
- Hybrid Retrieval
- Legal Knowledge Graphs
- Graph-based reasoning
- Validation layers
- Graph Neural Networks (future extension)

---

# 2. Research Problem

How can graph-enhanced reasoning and validation mechanisms reduce hallucinations and improve explainability in Vietnamese legal question answering systems?

---

# 3. Research Objectives

## Primary Objective

Develop a grounded Vietnamese legal QA system capable of:
- multi-hop legal reasoning
- citation-grounded explanation
- temporal legal validation
- hallucination reduction

---

## Secondary Objectives

- Construct a Vietnamese legal knowledge graph
- Explore graph-aware legal retrieval
- Evaluate validation-based hallucination mitigation
- Investigate GNN-enhanced legal reasoning

---

# 4. Research Questions

---

# RQ1

Can graph-enhanced retrieval improve Vietnamese legal QA compared to traditional RAG systems?

---

# RQ2

Can validation layers reduce hallucinations and unsupported legal claims?

---

# RQ3

Can legal knowledge graphs improve citation grounding and explainability?

---

# RQ4

Can Graph Neural Networks improve multi-hop legal reasoning over legal knowledge graphs?

---

# 5. Research Hypotheses

---

# H1

Hybrid retrieval combined with legal graph retrieval improves retrieval quality over vanilla RAG.

---

# H2

Graph-aware reasoning improves citation grounding and explanation quality.

---

# H3

Validation layers reduce hallucination rates in generated legal answers.

---

# H4

GNN-enhanced graph reasoning improves implicit legal relationship modeling.

---

# 6. Proposed Methodology

The proposed system combines:
- retrieval-based methods
- graph reasoning
- validation mechanisms
- neural reasoning models

into a unified legal QA architecture.

---

# 6.1 Overall Pipeline

```text
User Query
    ↓
Hybrid Retrieval
(BM25 + Dense Retrieval + Reranker)
    ↓
Legal Knowledge Graph Retrieval
    ↓
Dynamic Subgraph Construction
    ↓
Validation Layer
    ↓
LLM Explanation Generation
    ↓
Grounded Legal Answer
````

---

# 6.2 Hybrid Retrieval

The retrieval system combines:

* sparse retrieval (BM25)
* dense retrieval (BGE-M3 embeddings)
* reranking

to improve legal document retrieval accuracy.

---

# 6.3 Legal Knowledge Graph

The system constructs a Vietnamese legal knowledge graph representing:

* legal hierarchy
* citation relationships
* amendment relationships
* applicability dependencies

---

# Example Node Types

| Node Type   | Description           |
| ----------- | --------------------- |
| LawDocument | Legal documents       |
| Article     | Điều                  |
| Clause      | Khoản                 |
| Point       | Điểm                  |
| LegalEntity | Organizations/persons |
| Violation   | Violations            |
| Penalty     | Penalties             |

---

# Example Edge Types

| Edge Type  | Description   |
| ---------- | ------------- |
| references | citation      |
| modifies   | amendment     |
| applies_to | applicability |
| overrides  | precedence    |
| belongs_to | hierarchy     |

---

# 6.4 Graph Retrieval

Instead of retrieving isolated chunks, the system dynamically retrieves connected legal subgraphs relevant to a user query.

This enables:

* multi-hop reasoning
* dependency tracing
* explainable legal traversal

---

# 6.5 Validation Layer

The validation layer aims to reduce hallucinations using structural constraints.

---

# Validators

## Citation Validator

Checks:

* whether citations exist
* citation consistency
* legal grounding

---

## Temporal Validator

Checks:

* whether regulations were active at queried timestamps
* amendment validity

---

## Contradiction Detector

Checks:

* conflicting legal statements
* incompatible citations

---

# 6.6 Graph Neural Networks (Future Extension)

The project explores GNN-based reasoning for learning implicit legal relationships.

Possible models:

* R-GCN
* HGT
* Temporal GNN

Potential applications:

* subgraph ranking
* node relevance prediction
* multi-hop legal reasoning

---

# 7. Dataset Strategy

---

# Initial Dataset Source

The initial phase uses:

* Vietnamese legal datasets from HuggingFace

---

# Future Dataset Sources

Potential future extensions:

* Vietnamese government legal portals
* VBPL datasets
* legal amendment databases

---

# Preprocessing Pipeline

The preprocessing stage includes:

* text normalization
* legal chunking
* citation parsing
* temporal parsing

---

# Chunking Strategy

Legal documents are chunked structurally by:

* Điều
* Khoản
* Điểm

instead of fixed token windows.

This preserves legal semantics and hierarchy.

---

# 8. Experimental Setup

---

# 8.1 Baselines

The project compares multiple systems:

| Baseline               | Description                 |
| ---------------------- | --------------------------- |
| Vanilla RAG            | standard semantic retrieval |
| Hybrid RAG             | BM25 + dense retrieval      |
| Graph RAG              | graph-enhanced retrieval    |
| Graph RAG + Validation | hallucination-aware         |
| Graph RAG + GNN        | future extension            |

---

# 8.2 Evaluation Metrics

---

## Retrieval Metrics

| Metric      | Purpose             |
| ----------- | ------------------- |
| Recall@K    | retrieval coverage  |
| MRR         | ranking quality     |
| Precision@K | retrieval precision |

---

## QA Metrics

| Metric            | Purpose            |
| ----------------- | ------------------ |
| Exact Match       | answer correctness |
| F1 Score          | semantic overlap   |
| Citation Accuracy | legal grounding    |

---

## Hallucination Metrics

| Metric                      | Purpose                     |
| --------------------------- | --------------------------- |
| Unsupported Claim Rate      | hallucination detection     |
| Citation Hallucination Rate | invalid citation generation |
| Contradiction Rate          | logical inconsistency       |

---

## Graph Metrics

| Metric             | Purpose                 |
| ------------------ | ----------------------- |
| Graph Coverage     | reasoning completeness  |
| Multi-hop Accuracy | graph traversal quality |

---

# 9. Ablation Studies

The project includes ablation studies to evaluate the contribution of each component.

---

# Planned Ablations

| Ablation                   | Purpose                      |
| -------------------------- | ---------------------------- |
| Remove graph retrieval     | measure graph impact         |
| Remove validation layer    | measure hallucination impact |
| Remove reranker            | measure ranking impact       |
| Remove temporal validation | measure temporal reasoning   |

---

# 10. Expected Contributions

---

# Contribution 1

A Vietnamese legal knowledge graph for legal reasoning research.

---

# Contribution 2

A graph-aware legal QA architecture for Vietnamese law.

---

# Contribution 3

A hallucination-aware legal validation framework.

---

# Contribution 4

A methodology for temporal legal reasoning in Vietnamese legal systems.

---

# Contribution 5 (Future)

Investigation of GNN-enhanced legal reasoning over legal graphs.

---

# 11. Novelty

The project introduces novelty through:

* graph-enhanced Vietnamese legal reasoning
* legal dependency modeling
* hallucination-aware validation
* temporal legal reasoning
* future GNN integration for legal QA

While graph reasoning and GNNs exist in general QA research, Vietnamese legal graph reasoning remains highly underexplored.

---

# 12. Risks and Challenges

---

# Data Challenges

* noisy legal formatting
* inconsistent citations
* incomplete amendment references

---

# Graph Challenges

* implicit legal relationships
* graph incompleteness
* temporal dependency complexity

---

# Evaluation Challenges

* limited legal QA benchmarks
* subjective legal interpretation
* hallucination measurement difficulty

---

# Research Risks

* insufficient labeled data
* graph scaling complexity
* retrieval bottlenecks

---

# 13. Scope Limitations

The project focuses on:

* statutory legal reasoning
* legal retrieval
* citation grounding
* hallucination reduction

The project does NOT aim to:

* replace lawyers
* perform courtroom strategy
* generate autonomous legal arguments
* provide official legal consultation

---

# 14. Future Directions

Potential future research directions include:

* neuro-symbolic reasoning
* legal argument mining
* precedent-based reasoning
* reinforcement learning over legal graphs
* multi-agent legal reasoning
* temporal graph neural networks

---

# 15. Expected Research Impact

This research aims to contribute to:

* Vietnamese Legal NLP
* Legal AI explainability
* Hallucination-aware QA systems
* Graph-based legal reasoning
* Neuro-symbolic legal AI

The project may serve as a foundation for future Vietnamese legal AI systems requiring:

* grounded reasoning
* explainability
* legal traceability
* temporal consistency
