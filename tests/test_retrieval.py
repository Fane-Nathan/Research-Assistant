"""Search, fusion, reranking and metrics, with no API key and no network."""

import numpy as np
import pytest
from rank_bm25 import BM25Okapi

from hybrid_search_rag.evaluation.retrieval_evaluator import RetrievalEvaluator
from hybrid_search_rag.retrieval_algorithm.hybrid_recommender import (
    HybridRecommender,
    NltkManager,
    RecommendationParams,
)
from hybrid_search_rag.retrieval_algorithm.reranker import ReRanker
from scripts.cli import chunk_text_by_sentences

CHUNKS = [
    {"entry_id": "a", "chunk_text": "Graph networks learn over nodes and edges."},
    {"entry_id": "b", "chunk_text": "Transformers use attention over tokens."},
    {"entry_id": "c", "chunk_text": "Reinforcement learning trains agents by reward."},
]


class FakeEmbedder:
    """Puts every query next to chunk b."""

    def encode(self, texts, task_type=None):
        return np.array([[0.0, 1.0, 0.0]])


@pytest.fixture
def recommender():
    return HybridRecommender(FakeEmbedder(), enable_query_preprocessing=False)


def recommend(recommender, query, top_n=3):
    nltk_manager = NltkManager()
    return recommender.recommend(
        query=query,
        resource_metadata=CHUNKS,
        resource_embeddings=np.eye(3),
        bm25_index=BM25Okapi([nltk_manager.tokenize_text(c["chunk_text"]) for c in CHUNKS]),
        params=RecommendationParams(
            semantic_candidates=3, keyword_candidates=3, fusion_k=60, top_n_final=top_n
        ),
    )


def test_a_chunk_that_wins_both_searches_comes_first(recommender):
    results = recommend(recommender, "attention tokens")
    assert results[0][0]["entry_id"] == "b"
    assert results[0][1] == pytest.approx(2 / 61)


def test_top_n_limits_the_results(recommender):
    assert len(recommend(recommender, "attention", top_n=1)) == 1


def test_fusion_adds_reciprocal_ranks(recommender):
    fused = recommender._reciprocal_rank_fusion([[(0, 9.0), (1, 8.0)], [(1, 5.0)]], k_rrf=60)
    assert fused == {0: pytest.approx(1 / 61), 1: pytest.approx(1 / 62 + 1 / 61)}


def test_reranker_reads_the_text_of_knowledge_base_chunks():
    class LengthModel:
        def predict(self, pairs):
            return [len(text) for _, text in pairs]

    reranker = ReRanker.__new__(ReRanker)
    reranker.model = LengthModel()
    scores = [score for _, score in reranker.rerank("q", CHUNKS)]
    assert scores == sorted((len(c["chunk_text"]) for c in CHUNKS), reverse=True)


def test_ranking_metrics(recommender):
    evaluator = RetrievalEvaluator(recommender)
    hit, mrr, ndcg = evaluator._calculate_ranking_metrics(["x", "a"], {"a"})
    assert (hit, mrr) == (1.0, 0.5)
    assert ndcg == pytest.approx(1 / np.log2(3))


def test_chunks_overlap_by_one_sentence():
    text = " ".join(f"Sentence number {i}." for i in range(1, 8))
    chunks = chunk_text_by_sentences(text, sentences_per_chunk=5, overlap_sentences=1)
    assert chunks[0].endswith("number 5.")
    assert chunks[1].startswith("Sentence number 5.")
