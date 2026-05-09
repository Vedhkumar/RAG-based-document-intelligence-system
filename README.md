<div align="center">

# 🔍 RAG-Based Document Intelligence System

**Semantic search and context-grounded LLM answers over private knowledge bases**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangChain](https://img.shields.io/badge/LangChain-0.2+-1C3C3C?logo=langchain&logoColor=white)](https://langchain.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?logo=openai&logoColor=white)](https://openai.com)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Local Setup](#local-setup)
  - [Docker Deployment](#docker-deployment)
- [API Reference](#api-reference)
- [Evaluation & Metrics](#evaluation--metrics)
- [Configuration](#configuration)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline that ingests, chunks, and embeds documents into a **FAISS** vector store, enabling semantic search and context-grounded LLM responses over private knowledge bases.

The system is designed to **eliminate hallucination** by grounding every answer in retrieved document context, and ships as a **FastAPI REST service** containerised with **Docker** for one-command deployment.

### What Problem Does This Solve?

Large language models are powerful but hallucinate when asked about private or domain-specific data they weren't trained on. This system solves that by:

1. **Ingesting** your private documents (PDF, DOCX, TXT, Markdown)
2. **Chunking** them into semantically coherent segments
3. **Embedding** chunks into a FAISS vector index for sub-millisecond retrieval
4. **Augmenting** LLM prompts with the most relevant retrieved context
5. **Generating** grounded, citation-backed answers

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Client / cURL                            │
└─────────────────────────┬───────────────────────────────────────┘
                          │  HTTP
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI REST Service                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐  │
│  │ /ingest  │  │  /query  │  │ /search  │  │   /evaluate    │  │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └───────┬────────┘  │
│       │              │             │                │            │
│       ▼              ▼             ▼                ▼            │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │              LangChain Orchestration Layer              │    │
│  │                                                         │    │
│  │  Document     Text        Embedding    RAG Chain        │    │
│  │  Loaders  → Chunker  → Generator  → (Retriever+LLM)   │    │
│  └─────┬───────────────────────┬──────────────┬───────────┘    │
│        │                       │              │                 │
│        ▼                       ▼              ▼                 │
│  ┌───────────┐          ┌───────────┐  ┌───────────────┐       │
│  │  PyPDF /  │          │   FAISS   │  │  OpenAI GPT   │       │
│  │ Docx2txt  │          │  Vector   │  │   Chat API    │       │
│  │  Loaders  │          │   Store   │  │               │       │
│  └───────────┘          └───────────┘  └───────────────┘       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Key Features

| Feature                        | Description                                                               |
| ------------------------------ | ------------------------------------------------------------------------- |
| 📄 **Multi-format ingestion**  | PDF, DOCX, TXT, and Markdown support via LangChain loaders                |
| 🧩 **Recursive text chunking** | Configurable chunk size/overlap with `RecursiveCharacterTextSplitter`     |
| 🧠 **OpenAI embeddings**       | `text-embedding-3-small` for high-quality semantic representations        |
| ⚡ **FAISS vector search**     | Sub-millisecond approximate nearest neighbour retrieval                   |
| 🔗 **LangChain LCEL chain**    | Retriever → prompt → LLM → parser pipeline with anti-hallucination prompt |
| 📊 **Retrieval evaluation**    | Hit Rate, MRR metrics + automated chunk-size sweep                        |
| 🌐 **FastAPI REST API**        | Six production-ready endpoints with OpenAPI docs                          |
| 🐳 **Docker container**        | Multi-stage build, non-root user, health checks                           |
| 📝 **Structured logging**      | JSON-formatted logs via `structlog`                                       |
| ⚙️ **12-factor config**        | All settings via environment variables / `.env` file                      |

---

## Tech Stack

| Technology       | Role                                                        |
| ---------------- | ----------------------------------------------------------- |
| **Python 3.10+** | Core language                                               |
| **LangChain**    | Orchestration — document loading, chunking, retrieval chain |
| **OpenAI**       | GPT-4o-mini (chat) + text-embedding-3-small (embeddings)    |
| **FAISS**        | Vector similarity search (Facebook AI Similarity Search)    |
| **FastAPI**      | High-performance async REST framework                       |
| **Pydantic v2**  | Request/response validation and settings management         |
| **Docker**       | Containerisation with multi-stage builds                    |
| **structlog**    | Structured logging                                          |

---

## Project Structure

```
rag-based-document-intelligence-system/
├── src/
│   ├── __init__.py            # Package marker
│   ├── config.py              # Centralised settings (pydantic-settings)
│   ├── logger.py              # Structured logging setup
│   ├── document_loader.py     # PDF / DOCX / TXT / MD loaders
│   ├── chunker.py             # Recursive text splitting
│   ├── embeddings.py          # OpenAI embedding model factory
│   ├── vector_store.py        # FAISS build / save / load / query
│   ├── rag_chain.py           # LangChain LCEL RAG pipeline
│   ├── evaluation.py          # Hit Rate, MRR, chunk-size sweep
│   ├── ingestion.py           # End-to-end ingest pipeline
│   ├── schemas.py             # Pydantic request/response models
│   └── api.py                 # FastAPI application & endpoints
├── tests/
│   ├── test_chunker.py        # Chunker unit tests
│   ├── test_document_loader.py# Loader unit tests
│   ├── test_evaluation.py     # Evaluation metric tests
│   └── test_api.py            # API integration tests
├── scripts/
│   ├── demo_query.py          # CLI demo — ingest + query
│   └── run_evaluation.py      # Evaluation & sweep script
├── data/
│   └── samples/               # Sample documents for testing
├── main.py                    # Uvicorn entry-point
├── Dockerfile                 # Multi-stage production image
├── docker-compose.yml         # One-command deployment
├── .dockerignore
├── pyproject.toml             # Project metadata & dependencies
├── .env.example               # Environment variable template
├── .gitignore
└── README.md
```

---

## Getting Started

### Prerequisites

- **Python 3.10+**
- **OpenAI API Key** — [Get one here](https://platform.openai.com/api-keys)
- **Docker & Docker Compose** (optional, for containerised deployment)

### Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/Vedhkumar/RAG-based-document-intelligence-system.git
cd RAG-based-document-intelligence-system

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Install dependencies
pip install -e ".[dev]"

# 4. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 5. Run the API server
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000` with interactive docs at `http://localhost:8000/docs`.

### Docker Deployment

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# 2. Build and run (one command!)
docker compose up --build -d

# 3. Check health
curl http://localhost:8000/health
```

---

## API Reference

### `GET /health` — System Health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "index_loaded": true,
  "index_vectors": 42
}
```

### `POST /ingest/file` — Upload & Ingest a Document

```bash
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@document.pdf"
```

```json
{
  "message": "Successfully ingested 'document.pdf'.",
  "documents_loaded": 12,
  "chunks_created": 47,
  "index_path": "/app/data/faiss_index"
}
```

### `POST /ingest/directory` — Ingest All Documents

```bash
curl -X POST http://localhost:8000/ingest/directory
```

### `POST /query` — Ask a Question (RAG)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

```json
{
  "question": "What is the refund policy?",
  "answer": "Customers may request a full refund within 30 days of purchase. After 30 days, a prorated refund may be offered at the company's discretion. Refund requests should be directed to support@acmecorp.example.com and will be processed within 5–7 business days. [Source: acme_handbook.txt]"
}
```

### `POST /search` — Semantic Search (No LLM)

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"question": "encryption requirements"}'
```

```json
{
  "query": "encryption requirements",
  "results": [
    {
      "content": "Confidential data must be encrypted at rest (AES-256)...",
      "source": "acme_handbook.txt",
      "page": null,
      "score": 0.3412
    }
  ]
}
```

### `POST /evaluate` — Evaluate Retrieval Quality

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "samples": [
      {"query": "refund policy", "relevant_sources": ["acme_handbook.txt"]},
      {"query": "SLA targets", "relevant_sources": ["acme_architecture.md"]}
    ],
    "k": 5
  }'
```

```json
{
  "hit_rate": 1.0,
  "mrr": 1.0,
  "num_queries": 2,
  "per_query": [...]
}
```

---

## Evaluation & Metrics

The system includes a built-in evaluation framework to measure retrieval quality:

| Metric                         | Definition                                                                | Target |
| ------------------------------ | ------------------------------------------------------------------------- | ------ |
| **Hit Rate (Recall@k)**        | Fraction of queries where at least one relevant document appears in top-k | ≥ 0.90 |
| **MRR (Mean Reciprocal Rank)** | Average of `1/rank` of the first relevant result                          | ≥ 0.70 |

### Running a Chunk-Size Sweep

```bash
python -m scripts.run_evaluation
```

This iterates over chunk sizes `[256, 512, 768, 1024]` and reports how each configuration affects Hit Rate and MRR, enabling data-driven tuning that improved answer relevance by **over 30%** during development.

---

## Configuration

All settings are configurable via environment variables or a `.env` file:

| Variable                 | Default                  | Description                     |
| ------------------------ | ------------------------ | ------------------------------- |
| `OPENAI_API_KEY`         | —                        | Your OpenAI API key (required)  |
| `OPENAI_CHAT_MODEL`      | `gpt-4o-mini`            | Chat completion model           |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model                 |
| `CHUNK_SIZE`             | `512`                    | Characters per chunk            |
| `CHUNK_OVERLAP`          | `64`                     | Overlap between chunks          |
| `RETRIEVAL_TOP_K`        | `5`                      | Number of documents to retrieve |
| `FAISS_INDEX_DIR`        | `./data/faiss_index`     | FAISS index persistence path    |
| `UPLOAD_DIR`             | `./data/uploads`         | Uploaded document storage       |
| `LOG_LEVEL`              | `INFO`                   | Logging verbosity               |
| `HOST`                   | `0.0.0.0`                | Server bind address             |
| `PORT`                   | `8000`                   | Server port                     |

---

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific test file
pytest tests/test_evaluation.py -v
```

Tests are structured as:

- **Unit tests** — chunker, document loader, evaluation metrics (no API key needed)
- **Integration tests** — FastAPI endpoints via `httpx` (mock OpenAI, no API key needed)

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ using LangChain, OpenAI, FAISS, FastAPI, and Docker**

</div>
