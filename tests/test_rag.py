"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from rag_service import retrieve, build_prompt, groundedness_score


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    k_val = 5
    results = retrieve("Android command line tools SDK", k=k_val)
    
    assert isinstance(results, list)
    assert len(results) <= k_val
    for item in results:
        assert isinstance(item, dict)
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    mock_contexts = [
        {"title": "Git Squash Rebase", "answer_text": "This is how you squash commits cleanly."},
        {"title": "Docker Setup Guide", "answer_text": "Expose the ports and mount volumes locally."}
    ]
    query_str = "How do I clear local cache?"
    prompt = build_prompt(query_str, mock_contexts)
    
    # Assertions mapped precisely to the docstring constraints
    assert "Git Squash Rebase" in prompt
    assert "Docker Setup Guide" in prompt
    assert "Question: How do I clear local cache?" in prompt
    assert "Answer:" in prompt


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    mock_contexts = [
        {"title": "Python Programming", "answer_text": "List comprehensions provide a concise way to create lists."}
    ]
    unrelated_answer = "Cooking pasta requires boiling water and adding rock salt into the pot"
    score = groundedness_score(unrelated_answer, mock_contexts)
    
    assert isinstance(score, float)
    assert score <= 0.1