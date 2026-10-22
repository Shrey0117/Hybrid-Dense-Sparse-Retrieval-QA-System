# End-to-end codebase audit report

## Executive summary

The original app had multiple correctness and deployment risks despite its core one-based RRF calculation being correct. The most important issues were working-directory-relative paths, cache keys that did not fingerprint PDF contents, a globally shared upload directory, unchecked alignment among chunk metadata/BM25/FAISS artifacts, hardcoded sample-domain queries in the live benchmark, missing empty-result guards, and dashboard metrics labeled as ARES without an ARES evaluator.

The revised code resolves paths relative to `app.py`, scopes uploads to a Streamlit session, keys upload caching by filename/size/content SHA-256, validates sample artifacts against a manifest and index dimensions/counts, keeps retrieval ranking in a tested module, derives benchmark targets exclusively from the active corpus, and presents clear UI errors instead of unhandled Streamlit exceptions. The fake ARES metrics and stale static benchmark CSV were removed.

## Findings and fixes

| Severity | Finding in original code | Fix |
|---|---|---|
| High | `data`, `uploaded_docs`, and `artifacts` were relative to the process working directory. | All repository paths are based on `Path(__file__).resolve().parent`. |
| High | Uploaded index cache key used only `(filename, size)`, so different content with the same filename and size could reuse stale indexes. | SHA-256 of uploaded content is part of the cache key. |
| High | Every session wrote to and cleared one shared `uploaded_docs/` directory, creating cross-session contamination risk. | Each Streamlit session uses a separate upload directory; old files within that session are removed when the active upload set changes. |
| High | Artifact files were loaded if they merely existed; file-source consistency and FAISS/BM25/chunk counts were unchecked. | Added `artifacts/manifest.json` with hashes of the current PDFs and retrieval artifacts plus runtime validation of BM25/FAISS counts and metadata IDs. A mismatch rebuilds indexes from the present PDFs. |
| High | The benchmark used hardcoded institution-specific queries when an upload had fewer than four chunks, violating custom-corpus isolation. | The benchmark generates up to five pseudo-queries from chunks in the active corpus, including one-chunk/small-document cases. |
| High | A fallback PDF was silently created with hardcoded attendance/policy material when `data/` contained no PDFs. | Removed the invented fallback document. With no sample PDFs, the UI prompts the user to upload documents. |
| High | The UI showed fabricated “ARES Context Relevance” and constant “ARES Answer Faithfulness = 1.00”; neither was actually evaluated by ARES. | Replaced them with explicit query-term overlap/source-count diagnostics and clarified that these are not calibrated relevance or faithfulness scores. |
| Medium | Empty results could crash in answer synthesis or at `results[0]`; corrupt/scanned PDFs could be silently replaced with a fake chunk. | Empty queries/results return safely; unreadable PDFs and image-only PDFs produce actionable validation errors. |
| Medium | All models/index paths were touched regardless of mode, and a reranker failure could interrupt the query. | The four retrieval modes request only the encoders they need; cross-encoder reranking falls back to RRF order and is labeled in the UI. Model inference is configured for CPU. |
| Medium | RRF ranking logic had no isolated tests, and FAISS distances were replaced with a reciprocal-rank display score in dense-only mode. | Added `retrieval_core.py` and tests; dense-only displays the FAISS inner-product score, and RRF remains exactly `sum(1 / (60 + rank))` with ranks starting at one. |
| Medium | Most retrieval, synthesis, indexing, and benchmark actions were not guarded against exceptions. | Major UI operations catch errors, log technical traces server-side, and show an actionable message with optional technical details. |
| Low | `README.md` contained only a title, and the old `evaluation_results.csv` contained stale static metrics not used by the app. | Added setup/deployment/testing documentation and removed the unused static CSV. |

## Data and artifact consistency

At audit time, the archive contained four PDFs under `data/`. The chunk metadata contains 1,275 entries with unique contiguous IDs (`0`–`1274`), non-empty text, and source names matching those four present PDF files. Their pages range from 1 through 97. The new manifest records the exact SHA-256 hashes of these PDFs and the bundled index files. At runtime, the app additionally checks that BM25 corpus length, FAISS vector count, and metadata count agree before accepting the precomputed indexes.

When no upload is active, the current PDFs in `data/` are the default corpus. When uploads are active, only the currently selected upload set is indexed/searched. Code no longer hardcodes institution-specific course IDs, policy questions, or deleted sample document names into the UI or benchmark.

## Dependencies

The original `requirements.txt` covered the direct third-party imports (`streamlit`, PyMuPDF, NumPy, pandas, FAISS CPU, rank-bm25, sentence-transformers, and optional Groq). The revised file preserves these dependencies, adds conservative minimum versions, and bounds NumPy below 3. Standard-library modules require no installation.

## Verification performed in this environment

- `python -m py_compile app.py retrieval_core.py tests/test_retrieval_core.py` — passed.
- `python -m unittest discover -s tests -v` — 8 tests passed (RRF formula, fewer-than-K results in all four modes, undersized FAISS result sets, dense score ordering, hybrid/rerank candidate handling, reranker fallback, blank query).
- Inspected archive contents, extracted PDF metadata, checked chunk source names/IDs, and generated SHA-256 manifest values.

The current execution environment does not have Streamlit, FAISS, rank-bm25, sentence-transformers, or Groq installed, so the full browser app/model-download path was not executed here. Install `requirements.txt` and follow README's runtime smoke checks before production deployment. This report does not claim a complete live model inference test in the dependency-free audit environment.

## Recommended smoke checks

1. Run `python -m unittest discover -s tests -v`, then `streamlit run app.py`; ask one question in each of the four retrieval modes on the default PDFs.
2. Upload one small text-based PDF (fewer than three chunks) and verify retrieval/benchmark run without index errors and the banner lists only that PDF. Replace it with a different PDF having the same filename and byte size if possible; the content hash should force a new cache entry.
3. Copy the project to another directory and launch Streamlit from a different working directory. Confirm the sample artifacts are accepted when hashes match and that invalidated artifacts trigger a rebuild or a friendly error.
