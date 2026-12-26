# Grounded RAG Knowledge-Base Assistant & Evaluation Harness

A production-style **Retrieval-Augmented Generation (RAG)** system with strict source citations, hallucination-resistance checks, and an automated **Golden-Dataset Evaluation Gate** in GitHub Actions.

## Architecture

```mermaid
flowchart LR
    A["Markdown Docs (docs/)"] --> B["Section-Aware Chunker"]
    B --> C["Okapi BM25 Retriever"]
    D["User Question / Golden Dataset"] --> C
    C -->|"Top-K Chunks"| E["Grounded LLM Responder"]
    E -->|"Citation Verification"| F["Pydantic Answer Envelope"]
    F --> G["Eval Harness (Recall, Citations, Facts, Refusal)"]
    G --> H["GitHub Actions Quality Gate + Step Summary"]
```

## Features

- **Markdown-aware chunking & BM25 retrieval:** Splits SOPs/policies by headings with overlapping windows and ranks chunks with Okapi BM25 (zero heavy ML dependencies, fast CI runs).
- **Strict citation verification:** Strips any hallucinated document IDs not present in the retrieved context.
- **Golden-dataset evaluation harness (`rag-eval`):** Measures **Retrieval Recall@K**, **Citation Accuracy**, **Fact Coverage**, and **Unanswerable Refusal Accuracy** (hallucination trap).
- **CI Quality Gate:** Automatically blocks merges if the evaluation pass rate drops below threshold (`--min-pass-rate 0.80`).

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
rag-ask "What is the initial response SLA for a P1 production outage?" --dry-run
rag-eval --dry-run --min-pass-rate 0.80
```
