# Grounded RAG Knowledge-Base Assistant & Evaluation Harness

A **Retrieval-Augmented Generation (RAG)** system prototype with strict source citations, hallucination-resistance checks, and an automated **Golden-Dataset Evaluation Gate** in GitHub Actions.

**Status:** working prototype on sample documents — production-style patterns (citations, eval gates), not a production deployment.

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


---

## Demo (Dry-Run Evaluation Output)

**Command:**
```bash
PYTHONPATH=src python3 -c "import sys; sys.argv=['rag-eval','--docs','docs','--dataset','evals/golden_dataset.json','--dry-run']; from rag_eval.cli import eval_cmd; eval_cmd()"
```

**Captured Output:**
```json
{
  "mode": "dry_run",
  "total_cases": 5,
  "passed_cases": 5,
  "pass_rate": 1.0,
  "retrieval_recall_at_k": 1.0,
  "citation_accuracy": 1.0,
  "avg_fact_coverage": 1.0,
  "refusal_accuracy": 1.0,
  "gate_passed": true
}
```

## Test Results

**Command:** `PYTHONPATH=src pytest tests -v`
```text
tests/test_rag_eval.py::test_chunk_markdown_preserves_sections PASSED [ 20%]
tests/test_rag_eval.py::test_bm25_retrieves_relevant_document PASSED [ 40%]
tests/test_rag_eval.py::test_golden_eval_passes_in_dry_run PASSED [ 60%]
tests/test_rag_eval.py::test_generator_strips_hallucinated_citations PASSED [ 80%]
tests/test_rag_eval.py::test_unanswerable_trap_fails_if_model_hallucinates PASSED [100%]
5 passed in 0.35s
```

## Limitations
- **Lexical Retrieval Only (BM25):** Without dense embeddings or hybrid search, queries using synonyms absent from the source markdown may miss relevant chunks.
- **Small Golden Dataset:** Current evaluation suite covers 5 baseline cases (including 1 unanswerable hallucination trap); production deployments should expand to 50+ domain-specific cases.
- **Markdown Input Assumption:** Chunking is tuned for structured `.md` files; PDFs or tables require preprocessing.
