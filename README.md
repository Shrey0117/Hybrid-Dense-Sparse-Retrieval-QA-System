# Hybrid Dense–Sparse Retrieval QA System

A domain-agnostic PDF question-answering app using BM25 sparse retrieval, FAISS dense retrieval, reciprocal-rank fusion (RRF), and optional cross-encoder reranking. It runs inference on CPU and does not train or fine-tune models.

## Features

- **Four retrieval modes:** BM25 only, FAISS dense only, Hybrid RRF, and Hybrid RRF + cross-encoder reranking.
- **Session-isolated uploads:** when one or more PDFs are uploaded, only those PDFs are indexed and searched for that session. The `data/` sample corpus is bypassed.
- **Validated sample artifacts:** precomputed indexes are loaded only when their manifest, source-PDF content hashes, and artifact hashes match. Inconsistent or stale artifacts trigger an index rebuild from the PDFs currently in `data/`.
- **CPU inference:** sentence-transformer and cross-encoder model loading explicitly targets CPU. No GPU training is performed.
- **Source verification:** retrieved passages contain filename/page metadata and the UI attempts to preview/highlight the source page.
- **Optional Groq answer generation:** configure a Groq API key to use an external chat model. Without a key—or if the API call fails—the app produces a local extractive answer. Cloud-generated citations are not independently verified by an ARES evaluator.
- **Active-corpus benchmark:** benchmark pseudo-queries are generated from the current corpus; there are no institution-specific or removed-document queries hardcoded into the benchmark.

## Repository layout

```text
.
├── app.py
├── retrieval_core.py
├── requirements.txt
├── data/                         # default sample PDFs; dynamically discovered
├── artifacts/
│   ├── chunks_metadata.json
│   ├── bm25_sparse.pkl
│   ├── faiss_dense.index
│   └── manifest.json             # source/artifact hashes and index metadata
└── tests/
    └── test_retrieval_core.py
```

`uploaded_docs/` is created at runtime and ignored by Git. The app stores uploads in separate subdirectories per Streamlit session.

## Setup and run

Use Python 3.10 or 3.11 in a virtual environment for a conservative compatibility target.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:       source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The first run may download the embedding/reranker model weights to the local Hugging Face cache. This is model inference setup—not training—and all model objects are configured for CPU use. Deployments need network access during the first model download unless those weights are pre-cached in the runtime image.

### Optional Groq integration

Set `GROQ_API_KEY` as an environment variable or in Streamlit secrets. You may set `GROQ_MODEL` to a chat model available to your account; the default is `llama-3.3-70b-versatile`. The local extractive path remains available when no key is configured or the remote call fails.

## Artifact behavior

The `artifacts/manifest.json` file fingerprints the current PDFs and the three precomputed retrieval artifacts. If any hash or structural consistency check fails, the app rebuilds an in-memory index from the PDFs currently present in `data/`. Rebuilt artifacts are not written back to the repository automatically. Newly uploaded PDFs are always indexed dynamically and are not mixed with sample chunks.

The shipped BM25 pickle should only be loaded from a trusted repository copy. Do not replace it with a pickle supplied by an untrusted source.

## Tests and validation

Run the retrieval edge-case tests:

```bash
python -m unittest discover -s tests -v
```

The suite checks the RRF formula, empty queries, fewer-than-K candidates, real FAISS score ordering, reranking, and graceful fallback if the cross-encoder fails. To validate the full Streamlit runtime after installing requirements, launch `streamlit run app.py`, ask a question in each retrieval mode, then upload a different text-based PDF and confirm that the active-corpus banner lists only the uploaded file(s).

## Benchmark caveat

The live benchmark creates up to five pseudo-queries by taking the opening words of sampled active-corpus chunks and treating each source chunk as the one known target. Its metrics are a diagnostic smoke test, not a substitute for a manually labeled relevance set. The UI intentionally does not report an ARES faithfulness score because no ARES evaluation model or independent faithfulness verifier is installed.
