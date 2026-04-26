"""
Unit tests for the evaluation module.
"""

from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.evaluation import EvalSample, evaluate_retrieval


def _make_doc(source: str, content: str = "...") -> Document:
    return Document(page_content=content, metadata={"source": source})


class TestEvaluateRetrieval:
    """Tests for ``evaluate_retrieval``."""

    def test_perfect_hit_rate(self):
        """All queries hit — HR = 1.0, MRR = 1.0."""
        store = MagicMock()
        store.similarity_search.return_value = [_make_doc("a.pdf")]

        samples = [
            EvalSample(query="q1", relevant_sources={"a.pdf"}),
            EvalSample(query="q2", relevant_sources={"a.pdf"}),
        ]
        result = evaluate_retrieval(store, samples, k=3)
        assert result.hit_rate == 1.0
        assert result.mrr == 1.0

    def test_zero_hit_rate(self):
        """No query hits — HR = 0.0, MRR = 0.0."""
        store = MagicMock()
        store.similarity_search.return_value = [_make_doc("z.pdf")]

        samples = [
            EvalSample(query="q1", relevant_sources={"a.pdf"}),
        ]
        result = evaluate_retrieval(store, samples, k=3)
        assert result.hit_rate == 0.0
        assert result.mrr == 0.0

    def test_partial_hit_rate(self):
        """One hit out of two queries — HR = 0.5."""
        store = MagicMock()
        store.similarity_search.side_effect = [
            [_make_doc("a.pdf")],
            [_make_doc("z.pdf")],
        ]

        samples = [
            EvalSample(query="q1", relevant_sources={"a.pdf"}),
            EvalSample(query="q2", relevant_sources={"b.pdf"}),
        ]
        result = evaluate_retrieval(store, samples, k=3)
        assert result.hit_rate == 0.5

    def test_mrr_second_rank(self):
        """Relevant doc at rank 2 → RR = 0.5."""
        store = MagicMock()
        store.similarity_search.return_value = [
            _make_doc("irrelevant.pdf"),
            _make_doc("a.pdf"),
        ]

        samples = [
            EvalSample(query="q1", relevant_sources={"a.pdf"}),
        ]
        result = evaluate_retrieval(store, samples, k=3)
        assert result.mrr == 0.5
