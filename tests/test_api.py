"""
Integration tests for the FastAPI REST service.

These tests use ``httpx.AsyncClient`` + ``app`` directly (no real server
required) and mock the OpenAI / FAISS layers so no API key is needed.
"""

import pytest
from httpx import ASGITransport, AsyncClient

from src.api import _state, app


@pytest.fixture(autouse=True)
def _reset_state():
    """Reset application state before each test."""
    _state.store = None
    _state.chain = None
    yield
    _state.store = None
    _state.chain = None


@pytest.mark.asyncio
async def test_health_no_index():
    """Health endpoint should report no index when nothing is loaded."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["index_loaded"] is False


@pytest.mark.asyncio
async def test_query_without_index():
    """Query endpoint should 400 when no index is loaded."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/query", json={"question": "hello?"})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_search_without_index():
    """Search endpoint should 400 when no index is loaded."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/search", json={"question": "hello?"})
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_ingest_unsupported_file():
    """Uploading an unsupported file type should 400."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/ingest/file",
            files={"file": ("test.xyz", b"hello", "application/octet-stream")},
        )
    assert resp.status_code == 400
