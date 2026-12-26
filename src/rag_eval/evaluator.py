"""Golden-dataset evaluation harness and CI quality gate."""

from __future__ import annotations

import json
from pathlib import Path

from rag_eval.generator import GroundedGenerator
from rag_eval.retriever import BM25Retriever
from rag_eval.schemas import EvalCaseResult, EvalReport, GoldenCase


def load_golden_dataset(path: Path) -> list[GoldenCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def run_evaluation(
    retriever: BM25Retriever,
    generator: GroundedGenerator,
    cases: list[GoldenCase],
    top_k: int = 3,
    min_pass_rate: float = 0.80,
) -> EvalReport:
    results: list[EvalCaseResult] = []

    for case in cases:
        retrieved = retriever.retrieve(case.question, top_k=top_k)
        envelope = generator.answer(case.question, retrieved)
        ans = envelope.response
        notes: list[str] = []

        if case.expect_unanswerable:
            retrieval_hit = True
            citation_hit = len(ans.citations) == 0
            fact_coverage = 1.0 if ans.unanswerable else 0.0
            refusal_correct = ans.unanswerable
            passed = refusal_correct
            if not refusal_correct:
                notes.append("Expected unanswerable refusal, but model answered.")
        else:
            retrieved_docs = [r.chunk.doc_id for r in retrieved]
            retrieval_hit = (
                case.expected_doc_id in retrieved_docs if case.expected_doc_id else True
            )
            citation_hit = (
                case.expected_doc_id in ans.citations if case.expected_doc_id else True
            )

            if case.required_facts:
                lower_ans = ans.answer.lower()
                matched = sum(1 for fact in case.required_facts if fact.lower() in lower_ans)
                fact_coverage = round(matched / len(case.required_facts), 2)
            else:
                fact_coverage = 1.0

            refusal_correct = not ans.unanswerable
            passed = retrieval_hit and citation_hit and refusal_correct and fact_coverage >= 0.5
            if not retrieval_hit:
                notes.append(f"Missed expected doc {case.expected_doc_id} in top-{top_k}.")
            if not citation_hit:
                notes.append(f"Missing citation {case.expected_doc_id}.")
            if fact_coverage < 0.5:
                notes.append(f"Low fact coverage: {fact_coverage:.0%}.")

        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                question=case.question,
                passed=passed,
                retrieval_hit=retrieval_hit,
                citation_hit=citation_hit,
                fact_coverage=fact_coverage,
                refusal_correct=refusal_correct,
                latency_ms=envelope.latency_ms,
                notes=notes,
            )
        )

    total = len(results) or 1
    passed_count = sum(1 for r in results if r.passed)
    pass_rate = round(passed_count / total, 2)

    return EvalReport(
        mode="dry_run" if generator.dry_run else "live",
        total_cases=len(results),
        passed_cases=passed_count,
        pass_rate=pass_rate,
        retrieval_recall_at_k=round(sum(1 for r in results if r.retrieval_hit) / total, 2),
        citation_accuracy=round(sum(1 for r in results if r.citation_hit) / total, 2),
        avg_fact_coverage=round(sum(r.fact_coverage for r in results) / total, 2),
        refusal_accuracy=round(sum(1 for r in results if r.refusal_correct) / total, 2),
        gate_passed=pass_rate >= min_pass_rate,
        cases=results,
    )
