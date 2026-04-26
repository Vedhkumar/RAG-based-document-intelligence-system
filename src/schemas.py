"""
Pydantic request / response schemas for the FastAPI REST service.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Request Models ──────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    """Body for the ``/query`` endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The natural-language question to ask the knowledge base.",
        examples=["What is our refund policy?"],
    )


class EvalSampleIn(BaseModel):
    """A single evaluation sample sent by the client."""

    query: str = Field(..., min_length=1)
    relevant_sources: list[str] = Field(
        ...,
        min_length=1,
        description="File paths / source IDs considered ground-truth relevant.",
    )


class EvalRequest(BaseModel):
    """Body for the ``/evaluate`` endpoint."""

    samples: list[EvalSampleIn] = Field(..., min_length=1)
    k: int = Field(default=5, ge=1, le=50)


# ── Response Models ─────────────────────────────────────────────────────


class QueryResponse(BaseModel):
    """Response from the ``/query`` endpoint."""

    question: str
    answer: str


class IngestResponse(BaseModel):
    """Response from the ``/ingest`` endpoints."""

    message: str
    documents_loaded: int
    chunks_created: int
    index_path: str


class SearchResult(BaseModel):
    """A single semantic search hit."""

    content: str
    source: str
    page: str | int | None = None
    score: float | None = None


class SearchResponse(BaseModel):
    """Response from the ``/search`` endpoint."""

    query: str
    results: list[SearchResult]


class EvalResultOut(BaseModel):
    """Response from the ``/evaluate`` endpoint."""

    hit_rate: float
    mrr: float
    num_queries: int
    per_query: list[dict]


class HealthResponse(BaseModel):
    """Response from the ``/health`` endpoint."""

    status: str
    index_loaded: bool
    index_vectors: int | None = None
