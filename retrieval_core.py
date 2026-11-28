"""Small, testable retrieval primitives for the Streamlit application.

This module deliberately avoids importing Streamlit, FAISS, BM25, or transformer
packages so ranking logic can be unit-tested with lightweight stand-ins.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from math import isfinite
from typing import Any, Iterable, Sequence

import numpy as np

RRF_K = 60
SPARSE_MODE = "Sparse-only (BM25)"
DENSE_MODE = "Dense-only (FAISS)"
HYBRID_MODE = "Hybrid (RRF Fused)"
RERANK_MODE = "Hybrid + Rerank"
RETRIEVAL_MODES = (SPARSE_MODE, DENSE_MODE, HYBRID_MODE, RERANK_MODE)

# Raw logits from cross-encoder/ms-marco-MiniLM-L-6-v2, before any sigmoid.
CE_ABSTENTION_THRESHOLD = -4.2
CE_CHUNK_NOISE_FLOOR = -5.0  # Discard lower-ranked passages below this floor.
# Cosine similarity from normalized all-MiniLM-L6-v2 embeddings in FAISS.
DENSE_ABSTENTION_THRESHOLD = 0.25
BM25_ABSTENTION_THRESHOLD = 0.0  # Require strictly positive lexical evidence.


@dataclass
class RelevanceDecision:
    """Evidence and diagnostics for deciding whether to answer a query.

    For the hybrid underlying-signal check, ``top_score`` and ``threshold``
    report the dense comparison, with BM25 reported independently. A missing
    primary score is represented by NaN. A completed secondary verification
    reports its cross-encoder logit as the primary score.
    """

    is_relevant: bool
    kept_passages: list[dict[str, Any]]
    rejected_passages: list[dict[str, Any]]
    abstention_reason: str | None
    signal_name: str
    top_score: float
    threshold: float
    max_bm25: float | None = None
    max_dense_cosine: float | None = None


def tokenize(text: str) -> list[str]:
    """Tokenize text consistently for BM25 and simple lexical diagnostics."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())


def reciprocal_rank_fusion(
    ranked_lists: Iterable[Sequence[int]], k: int = RRF_K
) -> dict[int, float]:
    """Fuse zero-based document IDs using 1 / (k + 1-based rank).

    Ranks begin at 1, so with the default k=60 the first item contributes
    1/61. A repeated document within one input list is counted only once.
    """
    if k < 1:
        raise ValueError("RRF k must be at least 1")

    scores: dict[int, float] = {}
    for ranked_list in ranked_lists:
        seen: set[int] = set()
        for rank, raw_doc_id in enumerate(ranked_list, start=1):
            doc_id = int(raw_doc_id)
            if doc_id < 0 or doc_id in seen:
                continue
            seen.add(doc_id)
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _flat_scores(values: Any) -> np.ndarray:
    """Normalize model output shapes to a one-dimensional float array."""
    return np.asarray(values, dtype=float).reshape(-1)


def _predict_cross_encoder_logits(cross_encoder: Any, pairs: list[list[str]]) -> np.ndarray:
    scores = _flat_scores(cross_encoder.predict(pairs))
    if len(scores) != len(pairs) or not np.isfinite(scores).all():
        raise ValueError("Cross-encoder must return one finite logit per query-passage pair")
    return scores


def score_top_passage(query: str, passage: dict[str, Any], cross_encoder: Any) -> float:
    """Verify the passage that would be previewed using an already loaded model.

    The caller can retain the raw-signal decision if verification fails.
    """
    return float(_predict_cross_encoder_logits(cross_encoder, [[query, str(passage.get("text", ""))]])[0])


def _finite_score(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if isfinite(score) else None


def evaluate_relevance_guardrail(
    query: str,
    passages: Sequence[dict[str, Any]],
    mode: str,
    *,
    verification_logit: float | None = None,
) -> RelevanceDecision:
    """Decide whether ranked candidates support an answer without running models.

    Hybrid fusion and rerank fallback require at least one passing raw signal.
    A supplied verification logit can veto a passing sparse or hybrid result.
    Successful reranking uses its top logit directly and can prune weaker hits.
    The input rankings and passage dictionaries are left intact for callers.
    """
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    candidates = list(passages)
    top_passage = candidates[0] if candidates else {}
    score = _finite_score(top_passage.get("score"))
    reranked = mode == RERANK_MODE and not top_passage.get("_rerank_fallback")
    max_bm25 = max_dense_cosine = None

    if reranked:
        signal_name, threshold = "cross_encoder_logit", CE_ABSTENTION_THRESHOLD
        reason = "The top cross-encoder logit did not meet the relevance threshold."
        passes = score is not None and score >= threshold
    elif mode == DENSE_MODE:
        signal_name, threshold = "faiss_cosine", DENSE_ABSTENTION_THRESHOLD
        reason = "The top FAISS cosine similarity did not meet the relevance threshold."
        passes = score is not None and score >= threshold
    elif mode == SPARSE_MODE:
        signal_name, threshold = "bm25_score", BM25_ABSTENTION_THRESHOLD
        reason = "The top BM25 score did not provide positive lexical evidence."
        passes = score is not None and score > threshold
    else:
        signal_name, threshold = "hybrid_underlying_signals", DENSE_ABSTENTION_THRESHOLD
        reason = "Neither the dense nor the lexical retrieval signal met its relevance threshold."
        max_bm25 = _finite_score(top_passage.get("_max_bm25"))
        max_dense_cosine = _finite_score(top_passage.get("_max_dense_cosine"))
        score = max_dense_cosine
        dense_passes = score is not None and score >= DENSE_ABSTENTION_THRESHOLD
        sparse_passes = max_bm25 is not None and max_bm25 > BM25_ABSTENTION_THRESHOLD
        passes = dense_passes or sparse_passes

    abstention_reason = None if passes else reason
    verification_score = _finite_score(verification_logit)
    if not (query or "").strip():
        abstention_reason = "No query was provided."
    elif not candidates:
        abstention_reason = "No passages were retrieved."
    elif passes and not reranked and mode != DENSE_MODE and verification_score is not None:
        signal_name, threshold = "cross_encoder_logit", CE_ABSTENTION_THRESHOLD
        score = verification_score
        if score < threshold:
            abstention_reason = "Cross-encoder verification found insufficient relevance in the top passage."

    kept, rejected = [], []
    if abstention_reason is not None:
        rejected = candidates
    elif reranked:
        kept.append(candidates[0])
        for passage in candidates[1:]:
            logit = _finite_score(passage.get("score"))
            if logit is not None and logit >= CE_CHUNK_NOISE_FLOOR:
                kept.append(passage)
            else:
                rejected.append(passage)
    else:
        kept = candidates

    return RelevanceDecision(
        is_relevant=abstention_reason is None,
        kept_passages=kept,
        rejected_passages=rejected,
        abstention_reason=abstention_reason,
        signal_name=signal_name,
        top_score=score if score is not None else float("nan"),
        threshold=threshold,
        max_bm25=max_bm25,
        max_dense_cosine=max_dense_cosine,
    )


def retrieve_passages(
    query: str,
    chunks: list[dict[str, Any]],
    bm25: Any,
    faiss_index: Any,
    mode: str = RERANK_MODE,
    top_n: int = 4,
    bi_encoder: Any = None,
    cross_encoder: Any = None,
    pool_size: int = 20,
    rerank_pool_size: int = 12,
) -> tuple[list[dict[str, Any]], float]:
    """Retrieve passages with sparse, dense, RRF, or RRF + cross-encoder ranking.

    Index objects are supplied by the caller so model loading remains the UI's
    concern. If cross-encoder prediction fails, reranking mode degrades to the
    fused RRF order and marks each result with ``_rerank_fallback=True``.
    Fused results also carry the peak raw BM25 and cosine scores as private
    metadata for QA, while their displayed ``score`` remains the RRF score.
    Structural index mismatches raise ValueError for the UI to handle cleanly.
    """
    start = time.perf_counter()
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    if not (query or "").strip() or not chunks or int(top_n) <= 0:
        return [], (time.perf_counter() - start) * 1000.0

    result_count = min(int(top_n), len(chunks))
    candidate_count = min(max(1, int(pool_size)), len(chunks))
    tokens = tokenize(query)
    if not tokens:
        return [], (time.perf_counter() - start) * 1000.0

    sparse_ids: list[int] = []
    bm25_scores = np.asarray([], dtype=float)
    if mode in (SPARSE_MODE, HYBRID_MODE, RERANK_MODE):
        if bm25 is None:
            raise ValueError("BM25 index is unavailable")
        bm25_scores = _flat_scores(bm25.get_scores(tokens))
        if len(bm25_scores) != len(chunks):
            raise ValueError(
                f"BM25/chunk count mismatch ({len(bm25_scores)} scores for {len(chunks)} chunks)"
            )
        sparse_ids = np.argsort(-bm25_scores, kind="stable")[:candidate_count].astype(int).tolist()

    dense_ids: list[int] = []
    dense_scores_by_id: dict[int, float] = {}
    if mode in (DENSE_MODE, HYBRID_MODE, RERANK_MODE):
        if bi_encoder is None:
            raise ValueError("Dense retrieval requires the sentence-transformer encoder")
        if faiss_index is None:
            raise ValueError("FAISS index is unavailable")
        try:
            indexed_count = int(faiss_index.ntotal)
        except (AttributeError, TypeError, ValueError):
            indexed_count = len(chunks)
        dense_k = min(candidate_count, len(chunks), max(0, indexed_count))
        if dense_k > 0:
            query_embedding = bi_encoder.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            )
            query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
            distances, indices = faiss_index.search(query_embedding, dense_k)
            if len(indices) == 0:
                indices_row, distances_row = [], []
            else:
                indices_row = np.asarray(indices[0]).reshape(-1).tolist()
                distances_row = np.asarray(distances[0]).reshape(-1).tolist()
            for raw_id, raw_score in zip(indices_row, distances_row):
                doc_id = int(raw_id)
                if 0 <= doc_id < len(chunks) and doc_id not in dense_scores_by_id:
                    dense_ids.append(doc_id)
                    dense_scores_by_id[doc_id] = float(raw_score)

    rerank_fallback = False
    if mode == SPARSE_MODE:
        chosen = [(doc_id, float(bm25_scores[doc_id])) for doc_id in sparse_ids[:result_count]]
    elif mode == DENSE_MODE:
        chosen = [(doc_id, dense_scores_by_id[doc_id]) for doc_id in dense_ids[:result_count]]
    else:
        fused_scores = reciprocal_rank_fusion((sparse_ids, dense_ids), k=RRF_K)
        fused_ids = sorted(fused_scores, key=lambda doc_id: (-fused_scores[doc_id], doc_id))
        if mode == HYBRID_MODE:
            chosen = [(doc_id, fused_scores[doc_id]) for doc_id in fused_ids[:result_count]]
        else:
            shortlist = fused_ids[: min(max(1, int(rerank_pool_size)), len(fused_ids))]
            if not shortlist:
                chosen = []
            elif cross_encoder is None:
                rerank_fallback = True
                chosen = [(doc_id, fused_scores[doc_id]) for doc_id in shortlist[:result_count]]
            else:
                try:
                    pairs = [[query, str(chunks[doc_id].get("text", ""))] for doc_id in shortlist]
                    ce_scores = _predict_cross_encoder_logits(cross_encoder, pairs)
                    order = np.argsort(-ce_scores, kind="stable")[:result_count]
                    chosen = [(shortlist[int(position)], float(ce_scores[int(position)])) for position in order]
                except Exception:
                    rerank_fallback = True
                    chosen = [(doc_id, fused_scores[doc_id]) for doc_id in shortlist[:result_count]]

    hybrid_signals = {}
    if chosen and (mode == HYBRID_MODE or rerank_fallback):
        hybrid_signals = {
            "_max_bm25": max((float(score) for score in bm25_scores if isfinite(score)), default=None),
            "_max_dense_cosine": max((score for score in dense_scores_by_id.values() if isfinite(score)), default=None),
        }

    results: list[dict[str, Any]] = []
    for doc_id, score in chosen:
        # Never return a live reference to cached chunk metadata.
        item = dict(chunks[doc_id])
        item["score"] = float(score)
        item.update(hybrid_signals)
        if rerank_fallback and mode == RERANK_MODE:
            item["_rerank_fallback"] = True
        results.append(item)

    return results, (time.perf_counter() - start) * 1000.0
