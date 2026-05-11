# Lab Summary: Relevance Scoring & Rerankers for Trustworthy AI

## Project Goal

This lab explores how retrieval quality changes when you add explicit relevance scoring and a cross-encoder reranker to a RAG pipeline. The use case is grounded in the EU AI Act and a Trustworthy AI podcast transcript, with the goal of producing more accurate, auditable answers from retrieved context.

## What The Lab Demonstrates

The notebook builds a full retrieval-to-answer workflow:

1. Chunk source material from the podcast transcript and EU AI Act text.
2. Embed the chunks and index them in FAISS.
3. Retrieve top-k candidates with cosine similarity.
4. Score chunks with a blended relevance metric that combines semantic similarity and keyword overlap.
5. Rerank the retrieved chunks with Cohere's `rerank-english-v3.0` cross-encoder.
6. Feed the best passages into an LLM answer chain and return the response with sources.

## Main Takeaways

- Plain vector search is fast, but it can surface passages that look similar without truly answering the query.
- Relevance scoring makes retrieval behavior easier to inspect and compare.
- Reranking improves the quality of the final context passed to the LLM.
- Source logging supports transparency, oversight, and more trustworthy outputs for legal or compliance-oriented workflows.

## Tools And Stack

- Python
- LangChain
- OpenAI embeddings
- FAISS
- Cohere reranker
- `gpt-4o-mini`

## Lab Outcome

The finished notebook provides a side-by-side view of baseline retrieval versus reranked retrieval, showing how each stage affects latency, source diversity, and answer quality. It is a practical example of building a more reliable RAG pipeline for regulated or high-stakes content.
