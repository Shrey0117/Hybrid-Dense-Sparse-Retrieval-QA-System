import unittest
import numpy as np

from retrieval_core import (
    BM25_ABSTENTION_THRESHOLD,
    CE_ABSTENTION_THRESHOLD,
    CE_CHUNK_NOISE_FLOOR,
    DENSE_ABSTENTION_THRESHOLD,
    DENSE_MODE,
    HYBRID_MODE,
    RERANK_MODE,
    RETRIEVAL_MODES,
    SPARSE_MODE,
    evaluate_relevance_guardrail,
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


class PassageLogitsCrossEncoder:
    def __init__(self, logits_by_text):
        self.logits_by_text = logits_by_text

    def predict(self, pairs):
        return np.asarray([self.logits_by_text[text] for _query, text in pairs])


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


class RelevanceGuardrailTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"id": 0, "text": "The spot valuation method uses fair-market prices."},
            {"id": 1, "text": "Employees may take a paid sabbatical after seven years."},
            {"id": 2, "text": "Expense receipts must be filed by the final business day."},
        ]
        self.encoder = FakeEncoder()

    def cross_encoder_with_logits(self, logits):
        return PassageLogitsCrossEncoder({
            chunk["text"]: logit for chunk, logit in zip(self.chunks, logits)
        })

    def test_negative_reranker_logits_abstain_even_with_strong_retrieval_signals(self):
        query = "How long do spots last on the skin?"
        candidates, _ = retrieve_passages(
            query, self.chunks, FakeBM25([1.0, 0.0, 0.0]),
            FakeFaiss([0, 1, 2], [0.64, 0.31, 0.05]), RERANK_MODE,
            bi_encoder=self.encoder, cross_encoder=self.cross_encoder_with_logits([-7.0, -8.5, -9.0]),
        )

        decision = evaluate_relevance_guardrail(query, candidates, RERANK_MODE)

        self.assertFalse(decision.is_relevant)
        self.assertEqual(decision.kept_passages, [])
        self.assertEqual(decision.rejected_passages, candidates)
        self.assertTrue(decision.abstention_reason)
        self.assertEqual(decision.signal_name, "cross_encoder_logit")
        self.assertEqual(decision.top_score, -7.0)
        self.assertEqual(decision.threshold, CE_ABSTENTION_THRESHOLD)

    def test_passing_reranker_keeps_rank_one_and_prunes_below_the_noise_floor(self):
        query = "When can staff go on extended paid leave?"
        for top_logit in (2.8, CE_ABSTENTION_THRESHOLD):
            with self.subTest(top_logit=top_logit):
                candidates, _ = retrieve_passages(
                    query, self.chunks, FakeBM25([0.0, 0.0, 0.0]),
                    FakeFaiss([1, 0, 2], [0.2, 0.12, 0.05]), RERANK_MODE,
                    bi_encoder=self.encoder,
                    cross_encoder=self.cross_encoder_with_logits([
                        CE_CHUNK_NOISE_FLOOR, top_logit, CE_CHUNK_NOISE_FLOOR - 0.1,
                    ]),
                )

                decision = evaluate_relevance_guardrail(query, candidates, RERANK_MODE)

                self.assertTrue(decision.is_relevant)
                self.assertIsNone(decision.abstention_reason)
                self.assertEqual(decision.top_score, top_logit)
                self.assertEqual([item["id"] for item in candidates], [1, 0, 2])
                self.assertEqual(decision.kept_passages, candidates[:2])
                self.assertEqual(decision.rejected_passages, candidates[2:])

    def test_sparse_zero_top_score_abstains(self):
        query = "gibberish"
        candidates, _ = retrieve_passages(
            query, self.chunks, FakeBM25([0.0, 0.0, 0.0]), None, SPARSE_MODE,
        )

        decision = evaluate_relevance_guardrail(query, candidates, SPARSE_MODE)

        self.assertFalse(decision.is_relevant)
        self.assertEqual(decision.kept_passages, [])
        self.assertEqual(decision.rejected_passages, candidates)
        self.assertEqual(decision.signal_name, "bm25_score")
        self.assertEqual(decision.top_score, 0.0)
        self.assertEqual(decision.threshold, BM25_ABSTENTION_THRESHOLD)

    def test_sparse_optional_verifier_can_veto_a_lexical_fluke(self):
        query = "spot"
        candidates, _ = retrieve_passages(
            query, self.chunks, FakeBM25([1.1, 0.0, 0.0]), None, SPARSE_MODE,
        )

        unverified = evaluate_relevance_guardrail(query, candidates, SPARSE_MODE)
        confirmed = evaluate_relevance_guardrail(
            query, candidates, SPARSE_MODE, verification_logit=CE_ABSTENTION_THRESHOLD,
        )
        rejected = evaluate_relevance_guardrail(
            query, candidates, SPARSE_MODE, verification_logit=-8.0,
        )

        self.assertTrue(unverified.is_relevant)
        self.assertTrue(confirmed.is_relevant)
        self.assertFalse(rejected.is_relevant)
        self.assertEqual(rejected.kept_passages, [])
        self.assertEqual(rejected.rejected_passages, candidates)
        self.assertEqual(rejected.top_score, -8.0)
        self.assertEqual(rejected.threshold, CE_ABSTENTION_THRESHOLD)

    def test_dense_compares_top_cosine_against_its_own_floor(self):
        query = "paid time off"
        for cosine, expected in ((0.125, False), (DENSE_ABSTENTION_THRESHOLD, True)):
            with self.subTest(cosine=cosine):
                candidates, _ = retrieve_passages(
                    query, self.chunks, None, FakeFaiss([1, 0, 2], [cosine, 0.1, 0.03]),
                    DENSE_MODE, bi_encoder=self.encoder,
                )

                decision = evaluate_relevance_guardrail(query, candidates, DENSE_MODE)

                self.assertEqual(decision.is_relevant, expected)
                self.assertEqual(decision.kept_passages, candidates if expected else [])
                self.assertEqual(decision.rejected_passages, [] if expected else candidates)
                self.assertEqual(decision.signal_name, "faiss_cosine")
                self.assertEqual(decision.top_score, cosine)
                self.assertEqual(decision.threshold, DENSE_ABSTENTION_THRESHOLD)

    def test_hybrid_uses_raw_peak_signals_across_the_pools(self):
        query = "paid time off"
        cases = (
            (0.0, 0.125, False),
            (0.0, 0.5, True),
            (0.73, 0.125, True),
        )
        for bm25_score, cosine, expected in cases:
            with self.subTest(bm25_score=bm25_score, cosine=cosine):
                candidates, _ = retrieve_passages(
                    query, self.chunks, FakeBM25([bm25_score, 0.0, 0.0]),
                    FakeFaiss([1, 0, 2], [cosine, 0.1, 0.0]), HYBRID_MODE,
                    top_n=1, bi_encoder=self.encoder,
                )

                decision = evaluate_relevance_guardrail(query, candidates, HYBRID_MODE)

                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0]["id"], 0)
                self.assertAlmostEqual(candidates[0]["score"], 1 / 61 + 1 / 62)
                self.assertEqual(decision.is_relevant, expected)
                self.assertEqual(decision.kept_passages, candidates if expected else [])
                self.assertEqual(decision.rejected_passages, [] if expected else candidates)
                self.assertEqual(decision.signal_name, "hybrid_underlying_signals")
                self.assertAlmostEqual(decision.max_bm25, bm25_score)
                self.assertAlmostEqual(decision.max_dense_cosine, cosine)

    def test_hybrid_can_apply_optional_cross_encoder_verification(self):
        query = "spot"
        candidates, _ = retrieve_passages(
            query, self.chunks, FakeBM25([0.73, 0.0, 0.0]),
            FakeFaiss([0, 1, 2], [0.11, 0.08, 0.0]), HYBRID_MODE, bi_encoder=self.encoder,
        )

        unverified = evaluate_relevance_guardrail(query, candidates, HYBRID_MODE)
        rejected = evaluate_relevance_guardrail(
            query, candidates, HYBRID_MODE, verification_logit=-8.0,
        )

        self.assertTrue(unverified.is_relevant)
        self.assertFalse(rejected.is_relevant)
        self.assertEqual(rejected.rejected_passages, candidates)
        self.assertEqual(rejected.threshold, CE_ABSTENTION_THRESHOLD)

    def test_reranker_fallback_keeps_raw_rrf_ranks_and_uses_raw_signals(self):
        query = "paid time off"
        for cross_encoder in (None, BrokenCrossEncoder()):
            for cosine in (0.125, 0.5):
                with self.subTest(cross_encoder=cross_encoder, cosine=cosine):
                    bm25 = FakeBM25([0.0, 0.0, 0.0])
                    index = FakeFaiss([1, 0, 2], [cosine, 0.1, 0.0])
                    hybrid, _ = retrieve_passages(
                        query, self.chunks, bm25, index, HYBRID_MODE, bi_encoder=self.encoder,
                    )
                    fallback, _ = retrieve_passages(
                        query, self.chunks, bm25, index, RERANK_MODE, bi_encoder=self.encoder,
                        cross_encoder=cross_encoder,
                    )

                    decision = evaluate_relevance_guardrail(query, fallback, RERANK_MODE)

                    self.assertTrue(all(item["_rerank_fallback"] for item in fallback))
                    self.assertEqual(
                        [(item["id"], item["score"]) for item in fallback],
                        [(item["id"], item["score"]) for item in hybrid],
                    )
                    self.assertEqual(decision.signal_name, "hybrid_underlying_signals")
                    self.assertEqual(decision.is_relevant, cosine >= DENSE_ABSTENTION_THRESHOLD)

    def test_blank_and_empty_candidates_abstain_in_every_mode(self):
        for mode in RETRIEVAL_MODES:
            for query, candidates in (("  ", [{"score": 10.0}]), ("staff leave", [])):
                with self.subTest(mode=mode, query=query):
                    decision = evaluate_relevance_guardrail(query, candidates, mode)

                    self.assertFalse(decision.is_relevant)
                    self.assertEqual(decision.kept_passages, [])
                    self.assertEqual(decision.rejected_passages, candidates)
                    self.assertTrue(decision.abstention_reason)

    def test_nonfinite_top_scores_cannot_count_as_evidence(self):
        for mode in (SPARSE_MODE, DENSE_MODE, RERANK_MODE):
            for score in (float("nan"), float("inf")):
                with self.subTest(mode=mode, score=score):
                    candidate = {"score": score}
                    decision = evaluate_relevance_guardrail("staff leave", [candidate], mode)

                    self.assertFalse(decision.is_relevant)
                    self.assertEqual(decision.rejected_passages, [candidate])


if __name__ == "__main__":
    unittest.main()
