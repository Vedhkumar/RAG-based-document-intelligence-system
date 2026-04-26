"""
Retrieval quality evaluation — Hit Rate and Mean Reciprocal Rank (MRR).

These metrics measure how often the correct document(s) appear in the
top-*k* retrieved results and how high they rank, enabling data-driven
iteration on chunk size, overlap, and embedding strategy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """A single evaluation sample.

    Attributes:
        query: The search query.
        relevant_sources: Set of source identifiers (file paths, page ids)
            that are considered ground-truth relevant for this query.
    """

    query: str
    relevant_sources: set[str]


@dataclass
class EvalResult:
    """Aggregated evaluation metrics over a dataset of queries."""

    hit_rate: float = 0.0
    mrr: float = 0.0
    num_queries: int = 0
    per_query: list[dict] = field(default_factory=list)


def _source_key(doc: Document) -> str:
    """Extract a normalised source identifier from document metadata."""
    return str(doc.metadata.get("source", "")).strip()


def evaluate_retrieval(
    vector_store: FAISS,
    eval_samples: list[EvalSample],
    k: int = 5,
) -> EvalResult:
    """Evaluate retrieval quality using Hit Rate and MRR.

    **Hit Rate** (aka Recall@k):
        Fraction of queries where *at least one* relevant document
        appears in the top-*k* results.

    **Mean Reciprocal Rank** (MRR):
        Average of ``1 / rank`` of the first relevant document found,
        across all queries.  If no relevant document is retrieved, that
        query contributes 0.

    Args:
        vector_store: The FAISS vector store to evaluate against.
        eval_samples: A list of ``EvalSample`` objects.
        k: Number of documents to retrieve per query.

    Returns:
        An ``EvalResult`` with aggregate and per-query metrics.
    """
    total_hits = 0
    total_rr = 0.0
    per_query: list[dict] = []

    for sample in eval_samples:
        retrieved = vector_store.similarity_search(sample.query, k=k)
        retrieved_sources = [_source_key(doc) for doc in retrieved]

        # -- Hit Rate --------------------------------------------------------
        hit = any(src in sample.relevant_sources for src in retrieved_sources)
        if hit:
            total_hits += 1

        # -- Reciprocal Rank --------------------------------------------------
        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src in sample.relevant_sources:
                rr = 1.0 / rank
                break

        total_rr += rr

        per_query.append(
            {
                "query": sample.query,
                "hit": hit,
                "reciprocal_rank": round(rr, 4),
                "retrieved_sources": retrieved_sources,
            }
        )

    n = len(eval_samples) or 1
    result = EvalResult(
        hit_rate=round(total_hits / n, 4),
        mrr=round(total_rr / n, 4),
        num_queries=len(eval_samples),
        per_query=per_query,
    )

    logger.info(
        "evaluation_complete",
        hit_rate=result.hit_rate,
        mrr=result.mrr,
        queries=result.num_queries,
    )
    return result


def run_chunk_size_sweep(
    documents: list[Document],
    eval_samples: list[EvalSample],
    chunk_sizes: list[int] | None = None,
    chunk_overlap: int = 64,
    k: int = 5,
) -> list[dict]:
    """Run an evaluation sweep across multiple chunk sizes.

    For each chunk size the documents are re-chunked, re-embedded, and
    evaluated.  Returns a list of dicts summarising each run so that the
    best configuration can be selected programmatically.

    Args:
        documents: Raw (un-chunked) LangChain documents.
        eval_samples: Ground-truth query → relevant-source mappings.
        chunk_sizes: List of chunk sizes to try (default: common range).
        chunk_overlap: Overlap size for all runs.
        k: Top-k for retrieval.

    Returns:
        A list of ``{"chunk_size", "hit_rate", "mrr"}`` dicts.
    """
    # Import here to avoid circular dependency.
    from src.chunker import chunk_documents
    from src.vector_store import build_vector_store

    if chunk_sizes is None:
        chunk_sizes = [256, 512, 768, 1024]

    results: list[dict] = []

    for size in chunk_sizes:
        logger.info("sweep_iteration", chunk_size=size)
        chunks = chunk_documents(documents, chunk_size=size, chunk_overlap=chunk_overlap)
        store = build_vector_store(chunks)
        eval_result = evaluate_retrieval(store, eval_samples, k=k)
        results.append(
            {
                "chunk_size": size,
                "hit_rate": eval_result.hit_rate,
                "mrr": eval_result.mrr,
            }
        )

    logger.info("sweep_complete", results=results)
    return results
