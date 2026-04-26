"""
Document loaders — read PDF, DOCX, TXT, and Markdown files and return
LangChain ``Document`` objects with source metadata attached.
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document

from src.logger import get_logger

logger = get_logger(__name__)

# Mapping of file extensions to their LangChain loader class.
_LOADER_MAP: dict[str, type] = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}

SUPPORTED_EXTENSIONS: set[str] = set(_LOADER_MAP.keys())


def load_single_document(file_path: Path) -> list[Document]:
    """Load a single file and return a list of ``Document`` objects.

    Each document carries metadata ``{"source": "<abs-path>", "page": ...}``.
    """
    ext = file_path.suffix.lower()

    if ext not in _LOADER_MAP:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    loader_cls = _LOADER_MAP[ext]
    loader = loader_cls(str(file_path))

    docs = loader.load()
    logger.info(
        "loaded_document",
        path=str(file_path),
        pages=len(docs),
    )
    return docs


def load_documents_from_directory(directory: Path) -> list[Document]:
    """Recursively walk *directory* and load every supported file."""
    all_docs: list[Document] = []

    if not directory.exists():
        logger.warning("directory_not_found", path=str(directory))
        return all_docs

    for file_path in sorted(directory.rglob("*")):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                all_docs.extend(load_single_document(file_path))
            except Exception:
                logger.exception("load_error", path=str(file_path))

    logger.info(
        "loaded_directory",
        directory=str(directory),
        total_documents=len(all_docs),
    )
    return all_docs
