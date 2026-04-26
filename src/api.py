"""
FastAPI REST service for the RAG Document Intelligence System.

Endpoints
─────────
GET   /health           → system health & index status
POST  /ingest/file      → upload and ingest a single document
POST  /ingest/directory → ingest all files in the upload directory
POST  /query            → ask a question (RAG pipeline)
POST  /search           → semantic similarity search (no LLM)
POST  /evaluate         → evaluate retrieval quality (hit-rate, MRR)
"""

from __future__ import annotations

import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.chunker import chunk_documents
from src.config import settings
from src.document_loader import SUPPORTED_EXTENSIONS, load_single_document
from src.evaluation import EvalSample, evaluate_retrieval
from src.ingestion import get_or_create_store, ingest_directory, ingest_file
from src.logger import get_logger, setup_logging
from src.rag_chain import build_rag_chain, query_rag
from src.schemas import (
    EvalRequest,
    EvalResultOut,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchResponse,
    SearchResult,
)
from src.vector_store import (
    add_documents_to_store,
    build_vector_store,
    save_vector_store,
    similarity_search_with_scores,
)

logger = get_logger(__name__)


# ── Application state (mutable singletons) ──────────────────────────────
class _State:
    """Simple mutable container so we can swap the store at runtime."""

    store = None
    chain = None


_state = _State()


# ── Lifespan ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: configure logging, try to load persisted index."""
    setup_logging()
    logger.info("startup", host=settings.host, port=settings.port)

    # Ensure upload directory exists.
    settings.upload_dir.mkdir(parents=True, exist_ok=True)

    # Attempt to load an existing index on startup.
    try:
        _state.store = get_or_create_store()
        _state.chain = build_rag_chain(_state.store)
        logger.info("index_loaded_on_startup")
    except FileNotFoundError:
        logger.info("no_existing_index_at_startup")

    yield  # application runs here

    logger.info("shutdown")


# ── FastAPI app ──────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Document Intelligence System",
    description=(
        "Retrieval-Augmented Generation pipeline — ingest documents, "
        "perform semantic search, and get context-grounded LLM answers "
        "over private knowledge bases."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Return system health and index status."""
    index_loaded = _state.store is not None
    num_vectors = None
    if index_loaded:
        try:
            num_vectors = _state.store.index.ntotal
        except Exception:
            pass

    return HealthResponse(
        status="healthy",
        index_loaded=index_loaded,
        index_vectors=num_vectors,
    )


# ── Ingest ───────────────────────────────────────────────────────────────
@app.post("/ingest/file", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_uploaded_file(file: UploadFile = File(...)):
    """Upload a document (PDF, DOCX, TXT, MD) and add it to the index."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    # Persist to upload directory.
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    dest = settings.upload_dir / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Load and chunk.
    docs = load_single_document(dest)
    chunks = chunk_documents(docs)

    # Build or extend vector store.
    if _state.store is None:
        _state.store = build_vector_store(chunks)
    else:
        _state.store = add_documents_to_store(_state.store, chunks)

    index_path = save_vector_store(_state.store)
    _state.chain = build_rag_chain(_state.store)

    return IngestResponse(
        message=f"Successfully ingested '{file.filename}'.",
        documents_loaded=len(docs),
        chunks_created=len(chunks),
        index_path=str(index_path),
    )


@app.post("/ingest/directory", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_upload_directory():
    """Ingest all supported documents in the upload directory.

    This creates a fresh index from everything currently on disk.
    """
    try:
        _state.store = ingest_directory()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    _state.chain = build_rag_chain(_state.store)

    num_vectors = 0
    try:
        num_vectors = _state.store.index.ntotal
    except Exception:
        pass

    index_path = settings.faiss_index_dir.resolve()
    return IngestResponse(
        message="Directory ingestion complete.",
        documents_loaded=num_vectors,
        chunks_created=num_vectors,
        index_path=str(index_path),
    )


# ── Query (RAG) ─────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_endpoint(body: QueryRequest):
    """Ask a question — the answer is grounded in retrieved documents."""
    if _state.chain is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Use /ingest first.",
        )

    result = query_rag(_state.chain, body.question)
    return QueryResponse(**result)


# ── Semantic Search (no LLM) ────────────────────────────────────────────
@app.post("/search", response_model=SearchResponse, tags=["Search"])
async def search_endpoint(body: QueryRequest):
    """Return the most relevant document chunks for a query."""
    if _state.store is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Use /ingest first.",
        )

    hits = similarity_search_with_scores(_state.store, body.question)
    results = [
        SearchResult(
            content=doc.page_content,
            source=doc.metadata.get("source", "unknown"),
            page=doc.metadata.get("page"),
            score=round(float(score), 4),
        )
        for doc, score in hits
    ]
    return SearchResponse(query=body.question, results=results)


# ── Evaluation ──────────────────────────────────────────────────────────
@app.post("/evaluate", response_model=EvalResultOut, tags=["Evaluation"])
async def evaluate_endpoint(body: EvalRequest):
    """Evaluate retrieval quality with hit-rate and MRR."""
    if _state.store is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Use /ingest first.",
        )

    samples = [
        EvalSample(query=s.query, relevant_sources=set(s.relevant_sources))
        for s in body.samples
    ]
    result = evaluate_retrieval(_state.store, samples, k=body.k)
    return EvalResultOut(
        hit_rate=result.hit_rate,
        mrr=result.mrr,
        num_queries=result.num_queries,
        per_query=result.per_query,
    )
