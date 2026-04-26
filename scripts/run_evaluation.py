#!/usr/bin/env python3
"""
Sample evaluation script — demonstrates how to use the evaluation module
to measure retrieval quality and run a chunk-size sweep.

Usage:
    python -m scripts.run_evaluation
"""

from __future__ import annotations

import json
from pathlib import Path

from src.chunker import chunk_documents
from src.document_loader import load_documents_from_directory
from src.evaluation import EvalSample, evaluate_retrieval, run_chunk_size_sweep
from src.logger import setup_logging
from src.vector_store import build_vector_store

SAMPLE_DIR = Path("data/samples")


def main() -> None:
    setup_logging()

    # ── 1. Load sample documents ────────────────────────────────────
    print("=" * 60)
    print("RAG Document Intelligence — Retrieval Evaluation")
    print("=" * 60)

    docs = load_documents_from_directory(SAMPLE_DIR)
    if not docs:
        print(f"No documents found in {SAMPLE_DIR}. Add some first!")
        return

    # ── 2. Build index with default settings ────────────────────────
    chunks = chunk_documents(docs)
    store = build_vector_store(chunks)

    # ── 3. Define evaluation queries ────────────────────────────────
    # Map each question to the source file(s) that should be retrieved.
    eval_samples = [
        EvalSample(
            query="What is the refund policy?",
            relevant_sources={str(SAMPLE_DIR / "acme_handbook.txt")},
        ),
        EvalSample(
            query="How many vacation days do employees get?",
            relevant_sources={str(SAMPLE_DIR / "acme_handbook.txt")},
        ),
        EvalSample(
            query="What database does Acme use for metadata?",
            relevant_sources={str(SAMPLE_DIR / "acme_architecture.md")},
        ),
        EvalSample(
            query="What is the SLA target for API availability?",
            relevant_sources={str(SAMPLE_DIR / "acme_architecture.md")},
        ),
        EvalSample(
            query="What encryption is required for data at rest?",
            relevant_sources={str(SAMPLE_DIR / "acme_handbook.txt")},
        ),
    ]

    # ── 4. Evaluate ─────────────────────────────────────────────────
    print("\n── Single-config evaluation (chunk_size=512) ──")
    result = evaluate_retrieval(store, eval_samples, k=5)
    print(f"  Hit Rate : {result.hit_rate:.2%}")
    print(f"  MRR      : {result.mrr:.4f}")
    print(f"  Queries  : {result.num_queries}")

    for pq in result.per_query:
        status = "✓" if pq["hit"] else "✗"
        print(f"  {status}  RR={pq['reciprocal_rank']:.2f}  {pq['query']}")

    # ── 5. Chunk-size sweep ─────────────────────────────────────────
    print("\n── Chunk-size sweep ──")
    sweep = run_chunk_size_sweep(
        documents=docs,
        eval_samples=eval_samples,
        chunk_sizes=[256, 512, 768, 1024],
        k=5,
    )
    print(json.dumps(sweep, indent=2))


if __name__ == "__main__":
    main()
