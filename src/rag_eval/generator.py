"""Grounded RAG answer generator with strict citation verification and retries."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any

import requests
from pydantic import ValidationError

from rag_eval.schemas import AnswerEnvelope, GroundedAnswer, RetrievedChunk

SYSTEM_PROMPT = """You are a strictly grounded enterprise knowledge-base assistant.
Answer the user's question using ONLY the provided context chunks.

Return ONLY valid JSON with these exact keys:
- "answer": concise, accurate answer grounded in the context (or polite refusal if missing)
- "citations": array of exact "doc_id" filenames used to answer (empty array if unanswerable)
- "unanswerable": boolean (true ONLY if the context does not contain the answer)
- "confidence": float between 0.0 and 1.0
- "reasoning": brief justification citing which section supports the answer (max 400 chars)

Rules:
- NEVER invent facts, prices, SLAs, or policies not explicitly stated in the context.
- If the context does not answer the question, set "unanswerable": true and "citations": [].
"""


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    return json.loads(cleaned)


class GroundedGenerator:
    """OpenAI-compatible grounded responder with dry-run support."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        dry_run: bool = False,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key.strip()
        self.base_url = base_url.strip().rstrip("/")
        self.model = model.strip()
        self.dry_run = dry_run or not bool(self.api_key)
        self.max_retries = max_retries
        self.session = requests.Session()

    @classmethod
    def from_env(cls, force_dry_run: bool = False) -> GroundedGenerator:
        return cls(
            api_key=os.getenv("LLM_API_KEY", ""),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            dry_run=force_dry_run,
        )

    def answer(self, question: str, retrieved: list[RetrievedChunk]) -> AnswerEnvelope:
        start = time.monotonic()

        if self.dry_run:
            response = self._dry_run_answer(retrieved)
            latency_ms = int((time.monotonic() - start) * 1000)
            return AnswerEnvelope(
                question=question,
                mode="dry_run",
                latency_ms=latency_ms,
                retrieved=retrieved,
                response=response,
            )

        context_block = "\n\n---\n\n".join(
            f"doc_id: {item.chunk.doc_id}\nsection: {item.chunk.section}\n{item.chunk.text}"
            for item in retrieved
        ) or "NO RELEVANT CONTEXT FOUND."

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {question}",
            },
        ]

        valid_doc_ids = {item.chunk.doc_id for item in retrieved}
        prompt_tokens = 0
        completion_tokens = 0
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                content, p_tok, c_tok = self._call_llm(messages)
                prompt_tokens += p_tok
                completion_tokens += c_tok

                parsed = GroundedAnswer.model_validate(_extract_json(content))
                # Strip hallucinated citations not present in retrieved context
                parsed.citations = [c for c in parsed.citations if c in valid_doc_ids]

                latency_ms = int((time.monotonic() - start) * 1000)
                return AnswerEnvelope(
                    question=question,
                    mode="live",
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    retrieved=retrieved,
                    response=parsed,
                )
            except (json.JSONDecodeError, ValidationError) as err:
                last_error = err
                if attempt < self.max_retries:
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Fix JSON/schema error: {err}. Return ONLY valid JSON.",
                        }
                    )
                    continue
            except requests.RequestException as err:
                last_error = err
                if attempt == self.max_retries:
                    break
                time.sleep(min(2**attempt, 10) + random.uniform(0.1, 0.5))

        raise RuntimeError(f"RAG generation failed after retries: {last_error}")

    def _dry_run_answer(self, retrieved: list[RetrievedChunk]) -> GroundedAnswer:
        if not retrieved or retrieved[0].score < 0.5:
            return GroundedAnswer(
                answer="I don't have enough information in the knowledge base to answer that.",
                citations=[],
                unanswerable=True,
                confidence=0.90,
                reasoning="No sufficiently relevant chunks retrieved in dry-run mode.",
            )

        top = retrieved[0]
        citations = list(dict.fromkeys(r.chunk.doc_id for r in retrieved[:2]))
        body = top.chunk.text.split("\n", 1)[-1]
        return GroundedAnswer(
            answer=body,
            citations=citations,
            unanswerable=False,
            confidence=0.88,
            reasoning=f"Dry-run extractive answer from {top.chunk.doc_id}.",
        )

    def _call_llm(self, messages: list[dict[str, str]]) -> tuple[str, int, int]:
        resp = self.session.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "response_format": {"type": "json_object"},
                "temperature": 0.0,
                "messages": messages,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        return (
            data["choices"][0]["message"]["content"],
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )
