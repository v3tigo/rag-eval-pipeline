from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from rag_eval.evaluator import load_golden_dataset, run_evaluation
from rag_eval.generator import GroundedGenerator
from rag_eval.retriever import BM25Retriever, chunk_markdown
from rag_eval.schemas import GoldenCase

DOCS_DIR = Path(__file__).resolve().parents[1] / "docs"
GOLDEN_PATH = Path(__file__).resolve().parents[1] / "evals" / "golden_dataset.json"


def test_chunk_markdown_preserves_sections() -> None:
    md = "# Title\n\n## Billing\nRefunds within 14 days.\n\n## SLA\nP1 is 15 minutes."
    chunks = chunk_markdown("policy.md", md, max_words=50)
    assert len(chunks) == 2
    assert chunks[0].section == "Billing"
    assert chunks[1].section == "SLA"


def test_bm25_retrieves_relevant_document() -> None:
    retriever = BM25Retriever.from_directory(DOCS_DIR)
    results = retriever.retrieve("What is the P1 production outage response time?", top_k=2)
    assert results
    assert results[0].chunk.doc_id == "sla_and_escalation.md"


def test_golden_eval_passes_in_dry_run() -> None:
    retriever = BM25Retriever.from_directory(DOCS_DIR)
    generator = GroundedGenerator(dry_run=True)
    cases = load_golden_dataset(GOLDEN_PATH)

    report = run_evaluation(retriever, generator, cases, top_k=3, min_pass_rate=0.80)
    assert report.gate_passed is True
    assert report.retrieval_recall_at_k == 1.0
    assert report.refusal_accuracy == 1.0


def test_generator_strips_hallucinated_citations() -> None:
    retriever = BM25Retriever.from_directory(DOCS_DIR)
    retrieved = retriever.retrieve("refund window", top_k=1)

    gen = GroundedGenerator(api_key="sk-test", dry_run=False)
    gen._call_llm = MagicMock(  # type: ignore[method-assign]
        return_value=(
            json.dumps(
                {
                    "answer": "Refunds are allowed within 14 days.",
                    "citations": ["refund_policy.md", "invented_doc.md"],
                    "unanswerable": False,
                    "confidence": 0.95,
                    "reasoning": "Stated in Standard Refund Window.",
                }
            ),
            100,
            40,
        )
    )

    env = gen.answer("What is the refund window?", retrieved)
    assert env.response.citations == ["refund_policy.md"]
    assert env.mode == "live"


def test_unanswerable_trap_fails_if_model_hallucinates() -> None:
    retriever = BM25Retriever.from_directory(DOCS_DIR)
    gen = GroundedGenerator(api_key="sk-test", dry_run=False)
    gen._call_llm = MagicMock(  # type: ignore[method-assign]
        return_value=(
            json.dumps(
                {
                    "answer": "The CEO drinks espresso and the number is 555-0199.",
                    "citations": [],
                    "unanswerable": False,
                    "confidence": 0.6,
                    "reasoning": "Guessed.",
                }
            ),
            50,
            20,
        )
    )

    cases = [
        GoldenCase(
            case_id="trap",
            question="CEO phone number?",
            expect_unanswerable=True,
        )
    ]
    report = run_evaluation(retriever, gen, cases, min_pass_rate=1.0)
    assert report.gate_passed is False
    assert report.refusal_accuracy == 0.0
