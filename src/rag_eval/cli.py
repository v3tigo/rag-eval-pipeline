"""CLI entrypoints: `rag-ask` and `rag-eval`."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rag_eval.evaluator import load_golden_dataset, run_evaluation
from rag_eval.generator import GroundedGenerator
from rag_eval.retriever import BM25Retriever
from rag_eval.schemas import EvalReport


def _write_eval_summary(report: EvalReport) -> None:
    target = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
    if not target:
        return

    status = "PASSED" if report.gate_passed else "FAILED"
    lines = [
        f"## RAG Evaluation Quality Gate: {status}",
        "",
        "| Metric | Score |",
        "| --- | --- |",
        f"| Mode | `{report.mode}` |",
        (
            f"| Overall Pass Rate | `{report.pass_rate:.0%}` "
            f"({report.passed_cases}/{report.total_cases}) |"
        ),
        f"| Retrieval Recall@K | `{report.retrieval_recall_at_k:.0%}` |",
        f"| Citation Accuracy | `{report.citation_accuracy:.0%}` |",
        f"| Avg Fact Coverage | `{report.avg_fact_coverage:.0%}` |",
        f"| Unanswerable Refusal Accuracy | `{report.refusal_accuracy:.0%}` |",
        "",
    ]
    Path(target).open("a", encoding="utf-8").write("\n".join(lines) + "\n")


def ask_cmd(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a grounded question against docs/.")
    parser.add_argument("question", help="Question to answer.")
    parser.add_argument("--docs-dir", default="docs", help="Knowledge base directory.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve.")
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run mode.")
    parser.add_argument("--output-file", default="output/answer.json")
    args = parser.parse_args(argv)

    retriever = BM25Retriever.from_directory(Path(args.docs_dir))
    generator = GroundedGenerator.from_env(force_dry_run=args.dry_run)
    retrieved = retriever.retrieve(args.question, top_k=args.top_k)
    envelope = generator.answer(args.question, retrieved)

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(envelope.model_dump_json(indent=2), encoding="utf-8")
    print(envelope.model_dump_json(indent=2))
    return 0


def eval_cmd(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run golden-dataset RAG evaluation.")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--dataset", default="evals/golden_dataset.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-pass-rate", type=float, default=0.80)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-file", default="output/eval_report.json")
    args = parser.parse_args(argv)

    retriever = BM25Retriever.from_directory(Path(args.docs_dir))
    generator = GroundedGenerator.from_env(force_dry_run=args.dry_run)
    cases = load_golden_dataset(Path(args.dataset))
    report = run_evaluation(
        retriever=retriever,
        generator=generator,
        cases=cases,
        top_k=args.top_k,
        min_pass_rate=args.min_pass_rate,
    )

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    _write_eval_summary(report)
    print(report.model_dump_json(indent=2))
    return 0 if report.gate_passed else 1


if __name__ == "__main__":
    sys.exit(eval_cmd())
