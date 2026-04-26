"""
ASGI entry-point for Uvicorn.

Usage:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from src.api import app  # noqa: F401
