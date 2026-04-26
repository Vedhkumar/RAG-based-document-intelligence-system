"""
Ingestion pipeline — end-to-end helper that loads → chunks → embeds →
persists documents into the FAISS vector store in a single call.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS

from src.chunker import chunk_documents
from src.config import settings
from src.document_loader import load_documents_from_directory, load_single_document
from src.logger import get_logger
from src.vector_store import (
    add_documents_to_store,
    build_vector_store,
    load_vector_store,
    save_vector_store,
)

logger = get_logger(__name__)


def ingest_file(file_path: Path, store: FAISS | None = None) -> FAISS:
    """Ingest a single file into the vector store.

    If an existing ``store`` is provided the new chunks are *appended*;
    otherwise a fresh index is created.
    """
    docs = load_single_document(file_path)
    chunks = chunk_documents(docs)

    if store is None:
        store = build_vector_store(chunks)
    else:
        store = add_documents_to_store(store, chunks)

    save_vector_store(store)
    logger.info("ingested_file", path=str(file_path), chunks=len(chunks))
    return store


def ingest_directory(directory: Path | None = None) -> FAISS:
    """Ingest every supported file in *directory* (default: upload dir).

    Always creates a **fresh** index so the vector store is a faithful
    mirror of what is on disk.
    """
    target = directory or settings.upload_dir
    docs = load_documents_from_directory(Path(target))
    if not docs:
        raise FileNotFoundError(f"No supported documents found in {target}")

    chunks = chunk_documents(docs)
    store = build_vector_store(chunks)
    save_vector_store(store)
    logger.info(
        "ingested_directory",
        directory=str(target),
        documents=len(docs),
        chunks=len(chunks),
    )
    return store


def get_or_create_store() -> FAISS:
    """Return the persisted store if it exists, otherwise raise."""
    try:
        return load_vector_store()
    except FileNotFoundError:
        logger.warning("no_existing_index", hint="Upload documents first via /ingest")
        raise
