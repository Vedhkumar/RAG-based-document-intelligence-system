"""
Centralised configuration for the RAG Document Intelligence System.

All tuneable parameters are loaded from environment variables (or .env)
via pydantic-settings so that the application is 12-factor compliant.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings sourced from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── OpenAI ──────────────────────────────────────────────────────────
    openai_api_key: str = "sk-placeholder"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── Chunking ────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Retrieval ───────────────────────────────────────────────────────
    retrieval_top_k: int = 5

    # ── Storage paths ───────────────────────────────────────────────────
    faiss_index_dir: Path = Path("./data/faiss_index")
    upload_dir: Path = Path("./data/uploads")

    # ── Logging ─────────────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ── Server ──────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000


# Singleton settings instance — import this everywhere.
settings = Settings()
