"""
FAISS vector store — build, persist, load, and query a FAISS index
backed by LangChain's ``FAISS`` wrapper.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import settings
from src.embeddings import get_embedding_model
from src.logger import get_logger

logger = get_logger(__name__)


def build_vector_store(chunks: list[Document]) -> FAISS:
    """Create a fresh FAISS index from a list of document chunks.

    Returns the in-memory ``FAISS`` vector store.
    """
    if not chunks:
        raise ValueError("Cannot build a vector store from an empty chunk list.")

    embeddings = get_embedding_model()
    store = FAISS.from_documents(chunks, embeddings)

    logger.info("vector_store_built", num_vectors=len(chunks))
    return store


def save_vector_store(store: FAISS, directory: Path | None = None) -> Path:
    """Persist a FAISS index to disk.

    Args:
        store: The in-memory FAISS vector store.
        directory: Target directory (defaults to ``settings.faiss_index_dir``).

    Returns:
        The absolute path to the persisted index directory.
    """
    target = Path(directory or settings.faiss_index_dir)
    target.mkdir(parents=True, exist_ok=True)
    store.save_local(str(target))
    logger.info("vector_store_saved", path=str(target))
    return target.resolve()


def load_vector_store(directory: Path | None = None) -> FAISS:
    """Load a previously persisted FAISS index.

    Args:
        directory: Source directory (defaults to ``settings.faiss_index_dir``).

    Returns:
        The loaded ``FAISS`` vector store.

    Raises:
        FileNotFoundError: If the index directory does not exist.
    """
    source = Path(directory or settings.faiss_index_dir)
    if not source.exists():
        raise FileNotFoundError(f"No FAISS index found at {source}")

    embeddings = get_embedding_model()
    store = FAISS.load_local(
        str(source),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    logger.info("vector_store_loaded", path=str(source))
    return store


def add_documents_to_store(store: FAISS, chunks: list[Document]) -> FAISS:
    """Add new document chunks to an existing FAISS store (in-memory).

    The caller is responsible for calling ``save_vector_store`` afterwards
    if persistence is required.
    """
    store.add_documents(chunks)
    logger.info("documents_added", new_chunks=len(chunks))
    return store


def similarity_search(
    store: FAISS,
    query: str,
    k: int | None = None,
) -> list[Document]:
    """Run a similarity search and return the top-*k* documents."""
    top_k = k or settings.retrieval_top_k
    results = store.similarity_search(query, k=top_k)
    logger.info("similarity_search", query=query[:80], top_k=top_k, hits=len(results))
    return results


def similarity_search_with_scores(
    store: FAISS,
    query: str,
    k: int | None = None,
) -> list[tuple[Document, float]]:
    """Run a similarity search returning (Document, score) pairs."""
    top_k = k or settings.retrieval_top_k
    results = store.similarity_search_with_score(query, k=top_k)
    logger.info(
        "similarity_search_with_scores",
        query=query[:80],
        top_k=top_k,
        hits=len(results),
    )
    return results
