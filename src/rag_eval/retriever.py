"""Markdown-aware document chunker and pure-Python BM25 retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from rag_eval.schemas import DocumentChunk, RetrievedChunk

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will",
    "with", "what", "when", "where", "who", "how", "can", "do", "does", "we", "our",
    "you", "your", "if", "or", "not", "this", "these", "those",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def chunk_markdown(
    doc_id: str,
    content: str,
    max_words: int = 120,
    overlap_words: int = 25,
) -> list[DocumentChunk]:
    """Split markdown by headings first, then into overlapping word windows."""
    sections: list[tuple[str, str]] = []
    current_section = "Overview"
    buffer: list[str] = []

    for line in content.splitlines():
        if line.startswith("#"):
            if buffer:
                sections.append((current_section, "\n".join(buffer).strip()))
                buffer = []
            current_section = line.lstrip("#").strip() or "Section"
        else:
            buffer.append(line)

    if buffer:
        sections.append((current_section, "\n".join(buffer).strip()))

    chunks: list[DocumentChunk] = []
    idx = 0
    for section, body in sections:
        words = body.split()
        if not words:
            continue
        start = 0
        while start < len(words):
            window = words[start : start + max_words]
            chunk_text = f"[{doc_id} | {section}]\n" + " ".join(window)
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}::chunk_{idx}",
                    doc_id=doc_id,
                    section=section,
                    text=chunk_text,
                    token_count=len(tokenize(chunk_text)),
                )
            )
            idx += 1
            if start + max_words >= len(words):
                break
            start += max(1, max_words - overlap_words)

    return chunks


class BM25Retriever:
    """Okapi BM25 retriever over markdown/text knowledge bases."""

    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens: list[list[str]] = [tokenize(c.text) for c in chunks]
        self._doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._avg_dl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )

        df: Counter[str] = Counter()
        for toks in self._doc_tokens:
            for term in set(toks):
                df[term] += 1

        n_docs = len(self._doc_tokens)
        self._idf: dict[str, float] = {
            term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_directory(cls, docs_dir: Path, max_words: int = 120) -> BM25Retriever:
        chunks: list[DocumentChunk] = []
        for path in sorted(docs_dir.glob("*.md")):
            chunks.extend(chunk_markdown(path.name, path.read_text(encoding="utf-8"), max_words))
        return cls(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        scored: list[RetrievedChunk] = []
        for chunk, freqs, doc_toks in zip(
            self.chunks, self._doc_freqs, self._doc_tokens, strict=True
        ):
            dl = len(doc_toks) or 1
            score = 0.0
            for term in q_tokens:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1 - self.b + self.b * (dl / self._avg_dl))
                score += idf * ((tf * (self.k1 + 1)) / denom)
            if score > 0:
                scored.append(RetrievedChunk(chunk=chunk, score=round(score, 4)))

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
