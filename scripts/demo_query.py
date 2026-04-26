#!/usr/bin/env python3
"""
Quick CLI to ingest sample documents and run a query against the RAG chain.

Usage:
    python -m scripts.demo_query
"""

from __future__ import annotations

from pathlib import Path

from src.chunker import chunk_documents
from src.document_loader import load_documents_from_directory
from src.logger import setup_logging
from src.rag_chain import build_rag_chain, query_rag
from src.vector_store import build_vector_store, save_vector_store

SAMPLE_DIR = Path("data/samples")


def main() -> None:
    setup_logging()

    print("=" * 60)
    print("RAG Document Intelligence — Demo Query")
    print("=" * 60)

    # ── 1. Load & chunk ────────────────────────────────────────────
    docs = load_documents_from_directory(SAMPLE_DIR)
    if not docs:
        print(f"No documents found in {SAMPLE_DIR}. Add some first!")
        return

    chunks = chunk_documents(docs)
    print(f"Loaded {len(docs)} document(s), split into {len(chunks)} chunk(s).")

    # ── 2. Build vector store ──────────────────────────────────────
    store = build_vector_store(chunks)
    save_vector_store(store)
    print("FAISS index built and persisted.\n")

    # ── 3. Build RAG chain & query ─────────────────────────────────
    chain = build_rag_chain(store)

    questions = [
        "What is the refund policy?",
        "How many vacation days do full-time employees get?",
        "What database does Acme use for metadata storage?",
        "Explain the performance review process.",
    ]

    for q in questions:
        print(f"Q: {q}")
        result = query_rag(chain, q)
        print(f"A: {result['answer']}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()
