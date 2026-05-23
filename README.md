# Viet-LegalQA

![alt text](architect.drawio.png)

## Kien truc repo tam thoi (co the thay doi)

```
vn-legal-nsr/
│
├── README.md # Tài liệu chính của project, giải thích project làm gì, cách setup, cách chạy pipeline
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .env
│
├── configs/
│   ├── retrieval.yaml
│   ├── graph.yaml
│   ├── gnn.yaml
│   └── evaluation.yaml
│
├── data/
│   ├── raw/
│   │   └── hf_datasets/                     # Dataset gốc tải từ HuggingFace, chưa clean/chunk
│   │
│   ├── processed/
│   │   ├── chunks/                          # Legal chunks sau preprocessing, chunk theo Điều/Khoản
│   │   ├── embeddings/                      # Embedding vectors của chunks
│   │   ├── kg/                              # Graph data export. node list, edge list,...
│   │   └── training_pairs/                  # QA pairs hoặc graph pairs cho training/eval
│   │
│   └── interim/                             # Data trung gian, Temporary preprocessing outputs
│
├── notebooks/
│   ├── retrieval/                           # Notebook test retrieval experiments
│   ├── graph/                               # Notebook visualize/test KG
│   ├── gnn/                                 # Notebook train/test GNN
│   └── evaluation/                          # Notebook visualize evaluation metrics
│
├── scripts/
│   ├── download_dataset.py                  # Download dataset từ HuggingFace
│   ├── preprocess.py                        # Chạy preprocessing pipeline
│   ├── build_embeddings.py                  # Generate embeddings cho chunks
│   ├── build_kg.py                          # Build knowledge graph từ legal corpus
│   ├── ingest_neo4j.py                      # Insert graph vào Neo4j
│   ├── train_gnn.py                         # Train GNN model
│   └── evaluate.py                          # Chạy evaluation pipeline
│
├── src/
│   │
│   ├── shared/
│   │   ├── schemas/
│   │   │   ├── chunk_schema.py              # Schema chuẩn cho legal chunks
│   │   │   ├── graph_schema.py              # Schema chuẩn cho nodes/edges
│   │   │   ├── query_schema.py              # Schema query input
│   │   │   └── answer_schema.py             # Schema output answer
│   │   │
│   │   ├── constants.py                     # Constants dùng chung toàn project
│   │   └── utils.py                         # Utility/helper functions
│   │
│   ├── ingestion/
│   │   ├── loaders/
│   │   │   ├── hf_loader.py                 # Load dataset từ HuggingFace
│   │   │   └── json_loader.py               # Load local JSON datasets
│   │   │
│   │   ├── preprocessing/
│   │   │   ├── clean_text.py                # Clean legal text
│   │   │   ├── legal_chunking.py            # Chunk luật theo Điều/Khoản
│   │   │   ├── citation_parser.py           # Parse legal citations
│   │   │   └── temporal_parser.py           # Parse hiệu lực thời gian
│   │   │
│   │   └── pipeline.py                      # Orchestrate ingestion pipeline
│   │
│   ├── retrieval/
│   │   ├── bm25/
│   │   │   ├── bm25_index.py                # Build BM25 index
│   │   │   └── bm25_search.py               # BM25 retrieval logic
│   │   │
│   │   ├── dense/
│   │   │   ├── embedder.py                  # Embedding model wrapper
│   │   │   ├── vector_store.py              # Vector DB interface
│   │   │   └── dense_retrieval.py           # Dense retrieval logic
│   │   │
│   │   ├── reranker/
│   │   │   └── reranker.py                  # Cross-encoder reranker
│   │   │
│   │   ├── hybrid/
│   │   │   └── hybrid_retriever.py          # Combine BM25 + dense retrieval
│   │   │
│   │   └── retrieval_pipeline.py            # Full retrieval pipeline
│   │
│   ├── kg/
│   │   ├── ontology/
│   │   │   ├── node_types.py                # Define node types
│   │   │   ├── edge_types.py                # Define edge relation types
│   │   │   └── schema.py                    # KG schema definition
│   │   │
│   │   ├── extraction/
│   │   │   ├── entity_extractor.py          # Extract legal entities
│   │   │   ├── citation_extractor.py        # Extract citations
│   │   │   ├── amendment_extractor.py       # Extract amendment relations
│   │   │   └── relation_extractor.py        # Extract graph relations
│   │   │
│   │   ├── neo4j/
│   │   │   ├── neo4j_client.py              # Neo4j database connection
│   │   │   ├── ingest_graph.py              # Insert graph into Neo4j
│   │   │   └── cypher_queries.py            # Cypher query templates
│   │   │
│   │   ├── graph_builder.py                 # Build graph structure
│   │   └── subgraph_constructor.py          # Retrieve/build relevant subgraphs
│   │
│   ├── gnn/
│   │   ├── datasets/
│   │   │   └── graph_dataset.py             # Dataset wrapper cho GNN
│   │   │
│   │   ├── models/
│   │   │   ├── rgcn.py                      # Relational GCN model
│   │   │   ├── hgt.py                       # Heterogeneous Graph Transformer
│   │   │   └── temporal_gnn.py              # Temporal-aware GNN
│   │   │
│   │   ├── training/
│   │   │   ├── trainer.py                   # GNN training
│   │   │   ├── losses.py                    # Loss functions
│   │   │   └── metrics.py                   # Training metrics
│   │   │
│   │   └── inference/
│   │       └── graph_reasoning.py           # GNN inference/reasoning logic
│   │
│   ├── validation/
│   │   ├── citation_validator.py            # Check citation correctness
│   │   ├── temporal_validator.py            # Check legal temporal validity
│   │   ├── contradiction_detector.py        # Detect conflicting answers/rules
│   │   └── confidence_estimator.py          # Estimate answer confidence
│   │
│   ├── llm/
│   │   ├── prompts/
│   │   │   ├── qa_prompt.txt                # Prompt template cho QA
│   │   │   └── explanation_prompt.txt       # Prompt template cho explanation
│   │   │
│   │   ├── generators/
│   │   │   ├── answer_generator.py          # Generate final legal answer
│   │   │   └── explanation_generator.py     # Generate legal explanation/proof
│   │   │
│   │   └── model_loader.py
│   │
│   ├── orchestration/
│   │   ├── pipeline.py                      # Main end-to-end pipeline
│   │   ├── graph_rag_pipeline.py            # Graph-RAG orchestration logic
│   │   └── state_manager.py                 # Store/manage pipeline state
│   │
│   └── evaluation/
│       ├── retrieval_eval.py                # Evaluate retrieval performance
│       ├── qa_eval.py                       # Evaluate QA performance
│       ├── graph_eval.py                    # Evaluate graph reasoning
│       ├── citation_eval.py                 # Evaluate citation correctness
│       ├── hallucination_eval.py            # Evaluate hallucination rate
│       └── ablation.py                      # Run ablation studies
│
├── experiments/
│   ├── baseline_rag/                        # Experiments cho vanilla RAG
│   ├── graph_rag/                           # Experiments cho Graph RAG
│   ├── graph_rag_gnn/                       # Experiments cho Graph + GNN
│   └── graph_rag_validator/                 # Experiments cho validation layer
│
├── outputs/
│   ├── logs/                                # Training/inference logs
│   ├── checkpoints/                         # Saved model checkpoints
│   ├── metrics/                             # Evaluation results
│   ├── predictions/                         # Generated answers/predictions
│   └── visualizations/                      # KG visualization, charts, graphs
│
└── tests/
    ├── retrieval/                           # Unit tests cho retrieval
    ├── kg/                                  # Unit tests cho graph/KG
    ├── gnn/                                 # Unit tests cho GNN
    └── validation/                           # Unit tests cho validators
```