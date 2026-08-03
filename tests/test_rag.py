"""Tests for RAG retrieval module."""

import os
import pytest
from src.rag import retrieve, format_context

_KB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base.json")


def test_retrieve_returns_docs_for_known_genre():
    docs = retrieve("pop", "happy", kb_path=_KB_PATH)
    assert len(docs) > 0


def test_retrieve_top_result_relevant_to_query():
    docs = retrieve("lofi", "chill", kb_path=_KB_PATH)
    # The lofi+chill combo doc or genre_lofi should appear
    ids = [d["id"] for d in docs]
    assert any("lofi" in i or "chill" in i for i in ids)


def test_retrieve_respects_top_k():
    docs = retrieve("pop", "happy", top_k=2, kb_path=_KB_PATH)
    assert len(docs) <= 2


def test_retrieve_unknown_genre_returns_empty_or_partial():
    docs = retrieve("zydeco", "happy", kb_path=_KB_PATH)
    # May return some mood-matched docs but not crash
    assert isinstance(docs, list)


def test_format_context_non_empty():
    docs = retrieve("edm", "intense", kb_path=_KB_PATH)
    ctx = format_context(docs)
    assert isinstance(ctx, str)
    assert len(ctx) > 10


def test_format_context_empty_docs():
    ctx = format_context([])
    assert "No specific" in ctx
