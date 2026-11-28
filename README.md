# Viet-LegalQA

> **Agentic RAG for Vietnamese legal question answering.**
> This project benchmarks six retrieval strategies (naive, hybrid, reranker, graph, PPR, agentic) on Vietnamese legal documents, and ships a grounded Q&A system with citations and answer verification.
>
> **Key result:** the agentic strategy reaches **Recall@5 = 0.540** and **nDCG@10 = 0.523**, versus 0.488 and 0.406 for naive dense retrieval, at the cost of higher latency.

---

## Overview

**Viet-LegalQA** is a Vietnamese legal question-answering system built on Retrieval-Augmented Generation (RAG). It uses the [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) dataset and has two goals:

1. **Compare retrieval strategies** on a single Vietnamese gold set (naive, hybrid, reranker, graph, PPR, agentic).
2. **Provide a Q&A system with citations**, plus a verification step that limits unsupported answers.

### Retrieval strategies

| Strategy | Description |
|---|---|
| `naive` | Dense retrieval with embeddings stored in ChromaDB. |
| `hybrid` | BM25 (with Vietnamese word segmentation) combined with dense retrieval, fused by Reciprocal Rank Fusion (RRF). |
| `reranker` | Dense retrieval followed by cross-encoder reranking with `BAAI/bge-reranker-v2-m3`. |
| `graph` | Expands results along the citation graph between documents (amendments, replacements, references). |
| `ppr` | Personalized PageRank over the same citation graph. |
| `agentic` | Classifies the query (`factual`, `multi_hop`, `temporal`, `reasoning`), applies metadata filters, decomposes compound questions, prioritizes cited articles, reranks, then reorders results by scope and issuing authority. |

### Answer verification

Answers are generated with GPT-4.1 (configured in `configs/config.yaml`). They can then pass through a Chain-of-Verification step (`src/agents/cove.py`) and an answer gate (`src/agents/answer_gate.py`). Claims that the retrieved documents do not support are flagged with `[Cần xác nhận]` ("needs confirmation"), or the system declines to answer.

---

## Results

The latest benchmark results are in `results/benchmark_20260610_073554.csv` (six strategies) and `results/benchmark_20260610_081837.csv` (ablation). The gold set has about 295 labeled questions; this figure is inferred from the metric values.

### Strategy comparison

| Strategy | Recall@5 | nDCG@10 | MRR@10 | Precision@5 | MAP | Avg. latency |
|---|---|---|---|---|---|---|
| **agentic** | **0.540** | **0.523** | **0.541** | 0.203 | **0.472** | ~4.2 s |
| naive | 0.488 | 0.406 | 0.370 | **0.237** | 0.352 | ~0.35 s |
| reranker | 0.480 | 0.426 | 0.391 | 0.169 | 0.351 | ~4.7 s |
| ppr | 0.340 | 0.307 | 0.362 | 0.142 | 0.266 | ~7.1 s |
| graph | 0.335 | 0.303 | 0.347 | 0.149 | 0.255 | ~13.9 s |
| hybrid | 0.319 | 0.315 | 0.242 | 0.112 | 0.234 | ~2.3 s |

Observations:

- `agentic` leads on most ranking metrics. Compared with `naive`, Recall@5 is about 5 points higher and nDCG@10 about 12 points higher, at roughly an order of magnitude more latency.
- `naive` still has the highest Precision@5 and is the fastest.
- `hybrid`, `graph` and `ppr` score below `naive` on this gold set. A note in `configs/config.yaml` records that wider BM25 candidate pools added noise.

### Ablation of `agentic`

Each row removes one component from `agentic` (see `scripts/ablation.py`).

| Variant | Recall@5 | nDCG@10 | MRR@10 | MAP |
|---|---|---|---|---|
| `abl_full` (all components) | 0.541 | 0.525 | 0.547 | 0.472 |
| without scope/authority reorder | 0.497 | 0.486 | 0.487 | 0.418 |
| without rerank | 0.530 | 0.499 | 0.485 | 0.440 |
| without intent routing | 0.542 | 0.525 | 0.555 | 0.467 |
| without decomposition | 0.531 | 0.522 | 0.544 | 0.468 |
| without citation-first BM25 | 0.579 | 0.545 | 0.568 | 0.491 |

- **Scope reorder** contributes the most: removing it lowers Recall@5 by about 4 points and MAP by about 5 points.
- **Rerank** helps nDCG@10 and MRR@10.
- **Routing** and **decomposition** change results very little on this gold set.
- **Citation-first BM25** does not help at present: removing it gives higher scores. This is worth revisiting.


---

## Architecture

```
configs/            Configuration (config.yaml, setting.py; environment variables override YAML)
scripts/            ingest, run_benchmark, ablation, build_gold_set, ...
src/
  ingestion/        loader, cleaner, chunker (splits on Điều/Khoản/Điểm, i.e. Article/Clause/Point)
  indexing/         ChromaDB, BM25, embeddings
  retrieval/        dense, bm25, hybrid, reranker, graph, ppr, decompose, filters
  agents/           orchestrator, rag_agent, verifier (CoVe), answer_gate, query_understanding
  tools/            agent tools (retrieval, ingestion, evaluation)
  evaluation/       benchmark, metrics, gold_set, llm_judge
  api/              FastAPI: /query, /ingest/*, /benchmark
  ui/               Gradio interface
skills/             Per-strategy RAG descriptions for the agent
tests/              Unit tests
results/            Benchmark CSVs and comparison JSONs
```

The orchestrator (`src/agents/orchestrator.py`) uses [Deep Agents](https://github.com/langchain-ai/deepagents) and delegates to three subagents: `legal-rag` (question answering), `verifier-legal` (verification) and `ingestion` (index building).

Main components, per `configs/config.yaml`: `google/embeddinggemma-300m` embeddings, ChromaDB vector store (cosine distance), `BAAI/bge-reranker-v2-m3` reranker, 1000-character chunks with 200 overlap, and `gpt-4.1` generation at temperature 0.

---

## Getting started

### Requirements

- Python >= 3.11
- Docker and Docker Compose
- An LLM API key (OpenAI by default), set in `.env`
- An OpenAI-compatible embedding server (for example vLLM) running behind nginx. `docker-compose.yml` contains only the nginx load balancer, not the vLLM servers themselves.

### 1. Install dependencies

```powershell
pip install -e ".[all]"
```

You can also install individual extras: `api`, `ingest`, `ui`, `vn-nlp` (Vietnamese word segmentation for BM25), `dev`, `gemini`.

### 2. Configure

Put the required variables in `.env`. Commonly used ones (see `configs/setting.py`):

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key for the answer-generation LLM |
| `LLM_PROVIDER`, `LLM_MODEL` | Provider and model (default `openai`, `gpt-4.1`) |
| `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | Embedding endpoint and model |
| `CHROMA_HOST`, `CHROMA_PORT` | ChromaDB address |
| `HF_TOKEN` | Hugging Face token for downloading the dataset |

### 3. Start the services

```powershell
docker compose up -d
```

| Service | Port |
|---|---|
| Gradio UI | `7860` |
| FastAPI | `8001` |
| ChromaDB | `8010` |
| Chroma Admin | `3001` |
| Embedding load balancer | `8080` |

### 4. Build the indexes (run once)

```powershell
python scripts/ingest.py --sample 1000   # quick smoke test
python scripts/ingest.py                 # full run
python scripts/ingest.py --resume        # continue an interrupted run
```

This downloads the dataset, cleans the HTML, chunks the text, and builds the ChromaDB, BM25 and citation-graph indexes.

### 5. Ask questions

Use the Gradio UI at `http://localhost:7860`, or call the API (the example question asks for the steps to establish a limited liability company):

```powershell
curl -X POST http://localhost:8001/query -H "Content-Type: application/json" -d '{"question": "Thủ tục thành lập công ty TNHH gồm những bước nào?", "strategy": "agentic"}'
```

Endpoints: `POST /query`, `POST /ingest/start`, `GET /ingest/status`, `POST /benchmark`, `GET /health`. The exact request fields are defined in `src/api/schemas.py`; `strategy` defaults to `hybrid`.

---

## Running benchmarks

```powershell
python scripts/run_benchmark.py --strategy all
python scripts/run_benchmark.py --strategy naive,reranker,agentic --per-type
python scripts/run_benchmark.py --strategy agentic --judge-correctness
python scripts/run_benchmark.py --intent-accuracy
python scripts/ablation.py --per-type
```

Useful options: `--sample N` (number of questions), `--subset {topic,citation,multi_hop}`, `--ragas` (faithfulness, relevancy, context precision), `--judge-correctness` (LLM judge against reference answers). Results are written to `results/` as timestamped CSV files.

The gold set is read from `data/eval/gold_set.json` (see `scripts/build_gold_set.py` and `scripts/build_eval_set.py`).

## Testing

```powershell
pytest tests
```

---

## Limitations

- The results measure retrieval quality on a single gold set; the repository has no independent evaluation of final-answer correctness.
- `agentic` has roughly an order of magnitude higher latency than `naive`.
- The citation-first BM25 component has not shown a benefit (see the ablation).
