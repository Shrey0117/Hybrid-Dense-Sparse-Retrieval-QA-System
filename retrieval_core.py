"""Small, testable retrieval primitives for the Streamlit application.

This module deliberately avoids importing Streamlit, FAISS, BM25, or transformer
packages so ranking logic can be unit-tested with lightweight stand-ins.
"""
from __future__ import annotations

import re
import time
from typing import Any, Iterable, Sequence

import numpy as np

RRF_K = 60
SPARSE_MODE = "Sparse-only (BM25)"
DENSE_MODE = "Dense-only (FAISS)"
HYBRID_MODE = "Hybrid (RRF Fused)"
RERANK_MODE = "Hybrid + Rerank"
RETRIEVAL_MODES = (SPARSE_MODE, DENSE_MODE, HYBRID_MODE, RERANK_MODE)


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
                    ce_scores = _flat_scores(cross_encoder.predict(pairs))
                    if len(ce_scores) != len(shortlist):
                        raise ValueError("Cross-encoder returned an unexpected number of scores")
                    order = np.argsort(-ce_scores, kind="stable")[:result_count]
                    chosen = [(shortlist[int(position)], float(ce_scores[int(position)])) for position in order]
                except Exception:
                    rerank_fallback = True
                    chosen = [(doc_id, fused_scores[doc_id]) for doc_id in shortlist[:result_count]]

    results: list[dict[str, Any]] = []
    for doc_id, score in chosen:
        # Never return a live reference to cached chunk metadata.
        item = dict(chunks[doc_id])
        item["score"] = float(score)
        if rerank_fallback and mode == RERANK_MODE:
            item["_rerank_fallback"] = True
        results.append(item)

    return results, (time.perf_counter() - start) * 1000.0
