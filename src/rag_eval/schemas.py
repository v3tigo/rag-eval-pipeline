"""Strict Pydantic v2 schemas for RAG chunks, grounded answers, and evaluation reports."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    text: str
    token_count: int


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    score: float


class GroundedAnswer(BaseModel):
    answer: str = Field(..., min_length=1)
    citations: list[str] = Field(
        default_factory=list,
        description="List of doc_id values supporting the answer.",
    )
    unanswerable: bool = Field(
        default=False,
        description="True when the provided context does not contain enough information.",
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(default="", max_length=400)


class AnswerEnvelope(BaseModel):
    question: str
    mode: Literal["live", "dry_run"]
    latency_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retrieved: list[RetrievedChunk]
    response: GroundedAnswer


class GoldenCase(BaseModel):
    case_id: str
    question: str
    expected_doc_id: str | None = None
    required_facts: list[str] = Field(default_factory=list)
    expect_unanswerable: bool = False


class EvalCaseResult(BaseModel):
    case_id: str
    question: str
    passed: bool
    retrieval_hit: bool
    citation_hit: bool
    fact_coverage: float
    refusal_correct: bool
    latency_ms: int
    notes: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    mode: Literal["live", "dry_run"]
    total_cases: int
    passed_cases: int
    pass_rate: float
    retrieval_recall_at_k: float
    citation_accuracy: float
    avg_fact_coverage: float
    refusal_accuracy: float
    gate_passed: bool
    cases: list[EvalCaseResult]
