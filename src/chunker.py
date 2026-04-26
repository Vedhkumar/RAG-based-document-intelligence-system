"""
Text chunking — split raw documents into semantically coherent chunks
using LangChain's ``RecursiveCharacterTextSplitter``.

The chunk size and overlap are driven by ``settings.chunk_size`` and
``settings.chunk_overlap`` so they can be tuned without code changes.
"""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import settings
from src.logger import get_logger

logger = get_logger(__name__)


def get_text_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """Return a configured ``RecursiveCharacterTextSplitter``.

    Falls back to values from ``settings`` when not explicitly provided,
    making it easy to override during evaluation sweeps.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )


def chunk_documents(
    documents: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split a list of LangChain ``Document``s into smaller chunks.

    Each chunk inherits the metadata of its parent document so that
    provenance is always traceable.
    """
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)

    logger.info(
        "chunked_documents",
        input_docs=len(documents),
        output_chunks=len(chunks),
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
    )
    return chunks
