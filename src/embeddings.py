"""
Embedding factory — return the configured OpenAI embedding model.

Centralised so that every module shares the same model and API key.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from src.config import settings
from src.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> OpenAIEmbeddings:
    """Return a cached ``OpenAIEmbeddings`` instance.

    Uses ``settings.openai_embedding_model`` (default: ``text-embedding-3-small``).
    """
    logger.info(
        "init_embedding_model",
        model=settings.openai_embedding_model,
    )
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        openai_api_key=settings.openai_api_key,
    )
