# VN-Legal-NSR Architecture Document

Vietnamese Legal Neuro-Symbolic Reasoning System

---

# 1. Overview

VN-Legal-NSR is a graph-enhanced legal reasoning system designed for Vietnamese legal question answering.

The system aims to reduce hallucination and improve explainability by combining:

- Hybrid Retrieval
- Legal Knowledge Graphs
- Graph-based reasoning
- Validation layers
- LLM-based explanation generation

Unlike traditional RAG systems that rely purely on semantic similarity, VN-Legal-NSR introduces structured legal reasoning using legal dependencies, citation relationships, temporal validity, and graph traversal.

---

# 2. Core Objectives

The system is designed to support:

- Multi-hop legal reasoning
- Cross-document legal dependency traversal
- Citation-grounded answers
- Temporal legal validation
- Hallucination reduction
- Explainable legal QA

The system is NOT intended to replace professional lawyers or provide official legal advice.

---

# 3. High-Level System Architecture

```text
User Query
    ↓
Query Processing
    ↓
Hybrid Retrieval Layer
(BM25 + Dense Retrieval + Reranker)
    ↓
Legal Knowledge Graph Retrieval
    ↓
Dynamic Legal Subgraph Construction
    ↓
Validation Layer
    ├── Citation Validator
    ├── Temporal Validator
    └── Contradiction Detector
    ↓
LLM Explanation Generator
    ↓
Grounded Legal Answer
````

---

# 4. System Components

---

# 4.1 Query Processing Layer

## Purpose

Normalize and preprocess incoming user queries.

## Responsibilities

* Query cleaning
* Legal entity extraction
* Citation extraction
* Temporal expression parsing

## Example

Input:

```text
Doanh nghiệp FDI thành lập năm 2024 có được miễn thuế TNDN không?
```

Extracted:

* Entity: FDI enterprise
* Domain: Tax law
* Temporal constraint: 2024

---

# 4.2 Hybrid Retrieval Layer

## Purpose

Retrieve legally relevant documents and legal chunks.

## Retrieval Strategy

The system uses hybrid retrieval:

### Sparse Retrieval

* BM25
* Keyword matching

### Dense Retrieval

* BGE-M3 embeddings
* Semantic similarity search

### Reranking

* Cross-encoder reranker
* Improves ranking precision

---

## Output

Top-K legal chunks:

```json
[
  {
    "chunk_id": "...",
    "content": "...",
    "score": 0.92
  }
]
```

---

# 4.3 Legal Knowledge Graph Layer

## Purpose

Represent legal relationships and legal dependencies structurally.

The knowledge graph enables:

* legal traversal
* dependency reasoning
* citation tracing
* amendment tracking

---

# Graph Structure

## Node Types

| Node Type   | Description            |
| ----------- | ---------------------- |
| LawDocument | Legal document         |
| Article     | Điều                   |
| Clause      | Khoản                  |
| Point       | Điểm                   |
| LegalEntity | Organizations / actors |
| Violation   | Violations             |
| Penalty     | Penalties              |

---

## Edge Types

| Edge Type  | Description            |
| ---------- | ---------------------- |
| references | cites another law      |
| modifies   | amendment relationship |
| belongs_to | hierarchy              |
| applies_to | applicability          |
| overrides  | legal precedence       |

---

# Example

```text
Article 5
    └── references → Decree 100
```

---

# Technologies

* Neo4j
* Cypher queries

---

# 4.4 Dynamic Subgraph Construction

## Purpose

Construct a query-specific legal reasoning graph.

Instead of retrieving isolated chunks, the system dynamically builds a connected legal subgraph relevant to the query.

---

# Example

For a tax exemption query:

The system may retrieve:

* Corporate Income Tax Law
* Investment Law
* Related decrees
* Amendment regulations

and connect them into a single reasoning graph.

---

# Benefits

Compared to vanilla RAG:

* preserves legal relationships
* enables multi-hop reasoning
* improves explainability

---

# 4.5 Validation Layer

## Purpose

Reduce hallucination and improve legal consistency.

The validation layer checks whether generated claims satisfy legal constraints.

---

# Validators

## Citation Validator

Checks:

* citation existence
* citation correctness
* legal reference consistency

---

## Temporal Validator

Checks:

* whether a regulation was active at the queried time
* amendment validity

---

## Contradiction Detector

Checks:

* conflicting legal statements
* contradictory citations

---

# Output

Validated reasoning context with confidence score.

---

# 4.6 GNN Layer (Future Extension)

## Purpose

Learn implicit legal relationships beyond explicit graph edges.

The GNN layer aims to:

* improve subgraph relevance
* enhance multi-hop reasoning
* learn latent legal dependencies

---

# Candidate Models

| Model        | Purpose                   |
| ------------ | ------------------------- |
| R-GCN        | relational reasoning      |
| HGT          | heterogeneous legal graph |
| Temporal GNN | temporal legal reasoning  |

---

# Current Status

The initial system uses deterministic graph traversal.

GNN integration is planned as a research extension.

---

# 4.7 LLM Explanation Generator

## Purpose

Generate natural-language legal explanations.

The LLM does NOT directly invent legal reasoning.

Instead, it synthesizes:

* retrieved evidence
* validated graph context
* citation chains

into explainable answers.

---

# Input

* retrieved chunks
* legal subgraph
* validation results

---

# Output

```text
Answer:
...

Supporting Citations:
- Article X
- Clause Y

Reasoning Chain:
...
```

---

# 5. Data Flow

---

# Step 1 — Query Input

User submits a Vietnamese legal question.

---

# Step 2 — Retrieval

Hybrid retrieval retrieves relevant legal chunks.

---

# Step 3 — Graph Retrieval

Relevant legal entities are mapped into the legal KG.

---

# Step 4 — Subgraph Construction

A legal reasoning subgraph is dynamically constructed.

---

# Step 5 — Validation

Validation layer checks:

* citations
* temporal validity
* contradictions

---

# Step 6 — Answer Generation

LLM generates:

* grounded answer
* legal explanation
* citation chain

---

# 6. Dataset Pipeline

## Sources

Initial phase:

* HuggingFace Vietnamese legal datasets

Future phase:

* Vietnamese government legal portals
* VBPL datasets

---

# Preprocessing

The preprocessing pipeline includes:

* text cleaning
* legal chunking
* citation parsing
* temporal parsing

---

# Chunking Strategy

Chunks are split by:

* Điều
* Khoản
* Điểm

instead of fixed token windows.

This preserves legal structure.

---

# 7. Evaluation Strategy

The system will be evaluated using:

| Metric             | Purpose                |
| ------------------ | ---------------------- |
| Recall@K           | retrieval quality      |
| MRR                | ranking quality        |
| Citation Accuracy  | grounding              |
| Hallucination Rate | factual consistency    |
| Temporal Accuracy  | legal validity         |
| Graph Coverage     | reasoning completeness |

---

# Baselines

The project compares:

| Baseline               | Description              |
| ---------------------- | ------------------------ |
| Vanilla RAG            | standard retrieval       |
| Hybrid RAG             | BM25 + dense             |
| Graph RAG              | graph-enhanced retrieval |
| Graph RAG + Validation | hallucination-aware      |
| Graph RAG + GNN        | future extension         |

---

# 8. Research Contributions

Expected contributions include:

* Vietnamese legal knowledge graph construction
* Graph-aware legal QA pipeline
* Hallucination-aware legal validation framework
* Temporal legal reasoning methodology
* GNN-enhanced legal retrieval research

---

# 9. Current Scope

## Included

* Legal retrieval
* Knowledge graph construction
* Graph reasoning
* Validation layer
* Legal QA

---

## Excluded

* Courtroom litigation strategy
* Legal argument generation
* Autonomous legal agents
* Official legal consultation

---

# 10. Future Extensions

Possible future directions:

* Neuro-symbolic reasoning
* Multi-agent legal systems
* Legal argument mining
* Case-law reasoning
* Reinforcement learning for reasoning paths

---

# 11. Tech Stack

| Layer               | Technology              |
| ------------------- | ----------------------- |
| Retrieval           | BM25 + BGE-M3           |
| Vector DB           | FAISS / Qdrant          |
| Graph DB            | Neo4j                   |
| GNN                 | PyTorch Geometric       |
| LLM                 | Qwen / Sailor2 / SeaLLM |
| Backend             | Python                  |
| Experiment Tracking | MLflow / W&B            |

---

# 12. Design Philosophy

The system follows the principle:

Constrain legal reasoning structurally
instead of relying purely on probabilistic generation.


The architecture prioritizes:

* explainability
* grounded reasoning
* citation validity
* hallucination reduction

over fully autonomous legal generation.