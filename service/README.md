# RAG Service (screen-jpmorgan/service)

This README documents the Retrieval-Augmented Generation (RAG) pipeline implemented under `screen-jpmorgan/service`. It focuses on the technologies used, the design choices, and known limitations.

## Overview
- **Goal**: Answer questions grounded in JPMorgan 2025 PDFs.
- **Core stack**:
  - Orchestration: LangGraph state graph with Postgres checkpointer
  - LLMs: OpenAI chat models (via `langchain_openai`)
  - Retrieval: PostgreSQL with pgvector extension
  - Embeddings: `sentence-transformers` Qwen/Qwen3-Embedding-0.6B
  - Document loading/splitting: PyMuPDF + RecursiveCharacterTextSplitter

## Architecture and Flow
```mermaid
flowchart TD
    _start_ --> get_subqueries
    _start_ --> query_intent
    get_subqueries --> generate_embedding
    generate_embedding --> document_search
    query_intent --> document_search
    document_search --> get_response
    get_response --> _end_
```

- **Main graph**: `service/main.py`
  - Intent detection (`IntentAgent`) sets `use_forecast` and `use_mid_year` to determine source filters for vector similarity search.
  - Query formatting (`QueryAgent`) produces up to three subqueries based on the user query.
  - Embedding generation (`EmbeddingGenerator`) computes embeddings for each subquery.
  - Vector search (Postgres + pgvector): for each sub-query embedding, executes SQL against `jpmorgan.data_2025` using cosine distance.
  - Results aggregation: deduplicates by `chunk_idx`, filters very short chunks, then answers using `ResponseAgent`.
- **Agents**: in `/screen-jpmorgan/agents`
  - `IntentAgent` (structured output booleans for data source routing)
  - `QueryAgent` (subquery generator using chat history when present)
  - `ResponseAgent` (constructs final answer grounded only in retrieved documents)
- **State**: `service/graph_states.py` defines `OverallState` and returned `Document` shape.

## Ingestion Process

Implemented in `service/ingestion.py`:

1. **Loading**
   - Scans `./data/` for PDFs.
   - Loads pages via `PyMuPDFLoader`.
   - Splits with `RecursiveCharacterTextSplitter` (chunk size = 1000).

2. **Embedding**
   - Generates embeddings using `Qwen/Qwen3-Embedding-0.6B`.

3. **Storage**
   - Inserts chunks and vectors into Postgres (schema `jpmorgan.data_2025`).
   - Columns include: `source`, `page`, `chunk_index`, `split_method`, `embeddings`, `text`.

4. **Indexing**
   ```sql
   CREATE INDEX data_2025_embeddings_idx 
   ON jpmorgan.data_2025 
   USING hnsw (embeddings vector_cosine_ops)
   WITH (m = 12, ef_construction = 128);
   ```


## Document Schema

PostgreSQL table `jpmorgan.data_2025`:
- `id` (PK, serial)
- `source` (text)
- `page` (int)
- `chunk_index` (int)
- `split_method` (varchar)
- `embeddings` (vector(1024))
- `text` (text)


## Chunking
- Character‑based recursive splitting with a 500‑character overlap to reduce boundary loss.

Limitations:
- Not heading aware; concept boundaries can split. Consider semantic chunking.
- Header metadata is not currently included.
- Larger chunks increase embedding and query latency and token usage downstream.
- Currently, chart data is not included due to the chosen document loading process.

## Vector Store: Postgres + pgvector
- Distance operator: cosine distance via `<=>`.
- The query constrains the search space to improve precision:
  - Optional `WHERE` by `source` based on intent flags:
    - Forecast only: `data/outlook-2025-building-on-strength.pdf`
    - Mid‑year only: `data/mid-year-outlook-2025.pdf`
  - `ORDER BY embeddings <=> '[f1,f2,...]' LIMIT 20`

Limitations:
- Self‑managed vector database and index creation.
- pgvector is not suitable for very large datasets (>10M rows).
- Adding new metadata filters requires modifying the search query.

## Other Limitations
- No reranker due to time constraints (see other repos for examples).
- Hard‑coded DB URI; should be moved to `.env`.
- LangGraph flow lacks ReAct/CoT to iterate search based on missing information.
- Missing fact checker before returning final answer.
- Missing guardrails for query safety checks.
- Intent filters are hard coded to only covers for 2 sources now.
- Insufficient testing on RAG performance (faithfulness, relevance, recall).
- Synchornous DB calls for similarity search.
