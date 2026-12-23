import re

import nltk
import pytest

from hybrid_search_rag.retrieval_algorithm.hybrid_recommender import NltkManager


@pytest.fixture(autouse=True)
def simple_tokenizers(monkeypatch):
    """Plain tokenizers, so the tests need no NLTK download."""
    monkeypatch.setattr(NltkManager, "_nltk_checked_init", True)
    monkeypatch.setattr(
        NltkManager,
        "tokenize_text",
        classmethod(lambda cls, text, **_: re.findall(r"[a-z]{2,}", text.lower())),
    )
    monkeypatch.setattr(
        nltk, "sent_tokenize", lambda text: re.split(r"(?<=[.!?])\s+", text)
    )
