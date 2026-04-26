"""
Unit tests for the document loader module.
"""

from pathlib import Path

import pytest

from src.document_loader import SUPPORTED_EXTENSIONS, load_single_document


class TestSupportedExtensions:
    """Verify supported file types."""

    def test_has_pdf(self):
        assert ".pdf" in SUPPORTED_EXTENSIONS

    def test_has_docx(self):
        assert ".docx" in SUPPORTED_EXTENSIONS

    def test_has_txt(self):
        assert ".txt" in SUPPORTED_EXTENSIONS

    def test_has_md(self):
        assert ".md" in SUPPORTED_EXTENSIONS


class TestLoadSingleDocument:
    """Tests for ``load_single_document``."""

    def test_unsupported_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_single_document(Path("some_file.xyz"))

    def test_load_txt_file(self, tmp_path: Path):
        txt_file = tmp_path / "sample.txt"
        txt_file.write_text("Hello, this is a sample document for testing.")
        docs = load_single_document(txt_file)
        assert len(docs) >= 1
        assert "Hello" in docs[0].page_content
