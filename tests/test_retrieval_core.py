import unittest
import numpy as np

from retrieval_core import (
    DENSE_MODE,
    HYBRID_MODE,
    RERANK_MODE,
    SPARSE_MODE,
    reciprocal_rank_fusion,
    retrieve_passages,
)


class FakeBM25:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def get_scores(self, _tokens):
        return self.scores


class FakeEncoder:
    def encode(self, _texts, **_kwargs):
        return np.asarray([[1.0, 0.0]], dtype=np.float32)


class FakeFaiss:
    def __init__(self, order, scores=None):
        self.order = list(order)
        self.scores = list(scores if scores is not None else [1.0] * len(order))
        self.ntotal = len(order)

    def search(self, _query, k):
        ids = self.order[:k]
        scores = self.scores[:k]
        if len(ids) < k:
            ids += [-1] * (k - len(ids))
            scores += [float("-inf")] * (k - len(scores))
        return np.asarray([scores], dtype=np.float32), np.asarray([ids], dtype=np.int64)


class FakeCrossEncoder:
    def predict(self, pairs):
        return np.asarray([10.0 if "target" in text else 0.0 for _query, text in pairs])


class BrokenCrossEncoder:
    def predict(self, _pairs):
        raise RuntimeError("model unavailable")


class RetrievalCoreTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"id": 0, "text": "alpha unrelated passage", "source": "a.pdf", "page": 1},
            {"id": 1, "text": "beta target passage", "source": "b.pdf", "page": 1},
            {"id": 2, "text": "gamma other passage", "source": "c.pdf", "page": 2},
        ]
        self.bm25 = FakeBM25([0.1, 0.9, 0.3])
        self.encoder = FakeEncoder()
        self.index = FakeFaiss([2, 0, 1], [0.95, 0.7, 0.1])

    def test_rrf_uses_one_based_rank_and_k_60(self):
        scores = reciprocal_rank_fusion([[10, 20], [20, 30]])
        self.assertAlmostEqual(scores[10], 1 / 61)
        self.assertAlmostEqual(scores[20], (1 / 62) + (1 / 61))
        self.assertAlmostEqual(scores[30], 1 / 62)

    def test_sparse_mode_returns_fewer_than_k_without_crashing(self):
        results, _ = retrieve_passages(
            "alpha", self.chunks[:2], FakeBM25([0.5, 0.1]), None, SPARSE_MODE, top_n=6
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["id"], 0)

    def test_dense_mode_uses_actual_faiss_scores(self):
        results, _ = retrieve_passages(
            "alpha", self.chunks, None, self.index, DENSE_MODE, 2, bi_encoder=self.encoder
        )
        self.assertEqual([item["id"] for item in results], [2, 0])
        self.assertAlmostEqual(results[0]["score"], 0.95, places=5)

    def test_each_mode_handles_a_corpus_smaller_than_top_n(self):
        small_chunks = self.chunks[:2]
        small_bm25 = FakeBM25([0.8, 0.2])
        small_index = FakeFaiss([1, 0], [0.9, 0.2])
        for mode in (SPARSE_MODE, DENSE_MODE, HYBRID_MODE, RERANK_MODE):
            results, _ = retrieve_passages(
                "alpha", small_chunks, small_bm25, small_index, mode, top_n=6,
                bi_encoder=None if mode == SPARSE_MODE else self.encoder,
                cross_encoder=FakeCrossEncoder(),
            )
            self.assertLessEqual(len(results), 2, mode)
            self.assertTrue(all(0 <= item["id"] < 2 for item in results), mode)

    def test_dense_mode_handles_an_index_with_fewer_vectors_than_chunks(self):
        one_vector_index = FakeFaiss([0], [0.8])
        results, _ = retrieve_passages(
            "alpha", self.chunks, None, one_vector_index, DENSE_MODE, top_n=6,
            bi_encoder=self.encoder,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], 0)

    def test_hybrid_and_rerank_return_valid_candidates(self):
        hybrid, _ = retrieve_passages(
            "alpha", self.chunks, self.bm25, self.index, HYBRID_MODE, 2, bi_encoder=self.encoder
        )
        reranked, _ = retrieve_passages(
            "alpha", self.chunks, self.bm25, self.index, RERANK_MODE, 2,
            bi_encoder=self.encoder, cross_encoder=FakeCrossEncoder()
        )
        self.assertEqual(len(hybrid), 2)
        self.assertEqual(len(reranked), 2)
        self.assertEqual(reranked[0]["id"], 1)

    def test_reranker_failure_falls_back_to_rrf(self):
        results, _ = retrieve_passages(
            "alpha", self.chunks, self.bm25, self.index, RERANK_MODE, 2,
            bi_encoder=self.encoder, cross_encoder=BrokenCrossEncoder()
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(all(item.get("_rerank_fallback") for item in results))

    def test_blank_query_returns_no_results(self):
        results, _ = retrieve_passages("   ", self.chunks, self.bm25, self.index, SPARSE_MODE)
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
