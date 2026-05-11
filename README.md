# Relevance Scoring & Rerankers for Trustworthy AI & EU AI Act

A practical RAG (Retrieval-Augmented Generation) notebook demonstrating how **relevance scoring** and a **Cohere cross-encoder reranker** dramatically improve retrieval quality for a legal tech use case grounded in the EU AI Act.

## Pipeline Overview

```
Query
  │
  ▼
Vector Store (FAISS + OpenAI Embeddings)
  │  top-k candidates (k=10)
  ▼
Cohere Reranker (rerank-english-v3.0)
  │  top-n most relevant (n=3)
  ▼
LLM Answer Generation (gpt-4o-mini via LCEL chain)
```

## What's Inside

| Section | Description |
|---|---|
| 1. Install & Imports | All dependencies in one cell; corrected modern LangChain imports |

| 2. Placeholder Data | Trustworthy AI podcast transcript + EU AI Act key articles |
| 3. Chunking & Embedding | `RecursiveCharacterTextSplitter` → FAISS vector store |
| 4. Baseline Retrieval | Cosine similarity search — fast but semantically imprecise |
| 5. Relevance Scoring | Blended cosine + keyword overlap score per retrieved chunk |
| 6. Cohere Reranker | Cross-encoder reranking via `ContextualCompressionRetriever` |
| 7. Side-by-Side Comparison | Latency, source diversity, and top-chunk comparison |
| 8. RAG Answer Generation | LCEL chain returning the answer **and** source documents |
| 9. Key Takeaways | Summary table + EU AI Act alignment analysis |

## Requirements

- Python 3.9+
- An **OpenAI API key** (embeddings + chat)
- A **Cohere API key** (reranker)

Install all dependencies:

```bash
pip install langchain langchain-openai langchain-cohere langchain-community \
            langchain-classic \
            langchain-text-splitters faiss-cpu cohere tiktoken numpy
```

## Quick Start

1. Clone or download this repository.
2. Open `relevance_scoring_rerankers.ipynb` in JupyterLab, Jupyter Notebook, or VS Code.
3. In **Section 2 (Imports & API Keys)**, replace the placeholder strings:
   ```python
   os.environ["OPENAI_API_KEY"] = "sk-..."
   os.environ["COHERE_API_KEY"] = "..."
   ```
4. Run all cells top to bottom.

> To use your own data, replace `PODCAST_TRANSCRIPT` with Whisper output from your MP4  
> and `EU_AI_ACT` with text extracted from the official PDF (`PyMuPDF` or `pdfplumber`).

## Key Concepts

### Why reranking matters

Standard vector similarity search ranks chunks by **cosine distance in embedding space** — a chunk can score highly because it shares vocabulary with the query, even if it answers a different question. A cross-encoder reranker like Cohere scores the **query and passage jointly**, catching these false positives before they pollute the LLM's context.

### Relevance scoring

The notebook computes a **blended score** per chunk:

```
blended = 0.6 × cosine_similarity + 0.4 × keyword_overlap
```

This makes retrieval quality measurable and auditable — important for EU AI Act Article 13 (transparency).

### EU AI Act alignment

| Requirement | How this notebook addresses it |
|---|---|
| Article 13 — Transparency | Source documents are logged and cited in every answer |
| Article 14 — Human Oversight | Retrieved chunks are surfaced for human review |
| Article 15 — Accuracy & Robustness | Reranking reduces hallucinations from irrelevant context |
| Recital 47 — Trustworthy AI | Full pipeline is explainable and auditable |

## Production Next Steps

1. **Transcribe** your MP4 with [OpenAI Whisper](https://github.com/openai/whisper): `whisper podcast.mp4 --model medium --output_format txt`
2. **Ingest** the full EU AI Act PDF with `PyMuPDF` or `pdfplumber`
3. **Add metadata filtering** (e.g. `filter={"source": "eu_ai_act"}` for compliance-only queries)
4. **Evaluate** retrieval quality with [RAGAS](https://docs.ragas.io/)
5. **Hybrid search** — combine BM25 + vector search before reranking for better recall on rare terms

## Tech Stack

| Component | Library |
|---|---|
| Embeddings | `langchain-openai` — `text-embedding-3-small` |
| Vector store | `langchain-community` — FAISS |
| Reranker | `langchain-cohere` — `rerank-english-v3.0` |
| LLM | `langchain-openai` — `gpt-4o-mini` |
| Chain orchestration | `langchain-core` — LCEL (`RunnableParallel`, `RunnablePassthrough`) |
