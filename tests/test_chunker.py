"""
Unit tests for the text chunker module.
"""

from langchain_core.documents import Document

from src.chunker import chunk_documents, get_text_splitter


class TestGetTextSplitter:
    """Tests for ``get_text_splitter``."""

    def test_default_values(self):
        splitter = get_text_splitter()
        assert splitter._chunk_size > 0
        assert splitter._chunk_overlap >= 0

    def test_custom_values(self):
        splitter = get_text_splitter(chunk_size=256, chunk_overlap=32)
        assert splitter._chunk_size == 256
        assert splitter._chunk_overlap == 32


class TestChunkDocuments:
    """Tests for ``chunk_documents``."""

    def test_empty_input(self):
        result = chunk_documents([])
        assert result == []

    def test_short_document_is_single_chunk(self):
        docs = [Document(page_content="Hello world.", metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs, chunk_size=512)
        assert len(chunks) == 1
        assert chunks[0].page_content == "Hello world."

    def test_long_document_is_split(self):
        long_text = "word " * 500  # ~2500 chars
        docs = [Document(page_content=long_text, metadata={"source": "long.txt"})]
        chunks = chunk_documents(docs, chunk_size=256, chunk_overlap=32)
        assert len(chunks) > 1

    def test_metadata_is_preserved(self):
        docs = [
            Document(
                page_content="Some content " * 100,
                metadata={"source": "doc.pdf", "page": 3},
            )
        ]
        chunks = chunk_documents(docs, chunk_size=128, chunk_overlap=16)
        for chunk in chunks:
            assert chunk.metadata["source"] == "doc.pdf"
