from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable, Optional, Union
import re

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    text: str
    source: str
    index: int
    page: Optional[int] = None


class DocumentStore:
    def __init__(self, chunk_size: int = 900, overlap: int = 180) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = None

    def add_documents(self, documents: Iterable[tuple[str, Union[str, list[tuple[Optional[int], str]]]]]) -> None:
        for source, content in documents:
            pages = content if isinstance(content, list) else [(None, content)]
            for page, text in pages:
                for chunk_text in chunk_texts(clean_text(text), self.chunk_size, self.overlap):
                    if chunk_text:
                        self.chunks.append(
                            Chunk(text=chunk_text, source=source, index=len(self.chunks) + 1, page=page)
                        )

        if self.chunks:
            self._matrix = self._vectorizer.fit_transform(chunk.text for chunk in self.chunks)

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks or self._matrix is None:
            return []

        query_vector = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self._matrix).flatten()

        for i, chunk in enumerate(self.chunks):
            normalized_text = " ".join(chunk.text.lower().split())
            if normalized_text.startswith("contents part"):
                scores[i] = 0

        ranked_indexes = np.argsort(scores)[::-1][:top_k]

        return [(self.chunks[i], float(scores[i])) for i in ranked_indexes if scores[i] > 0]


def clean_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\x00", " ").splitlines()]
    return "\n".join(line for line in lines if line)


def chunk_texts(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end - overlap, start + 1)

    return chunks


def read_uploaded_file(name: str, content: bytes) -> Union[str, list[tuple[Optional[int], str]]]:
    suffix = Path(name).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(BytesIO(content))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]

    if suffix in {".txt", ".md", ".csv"}:
        return content.decode("utf-8", errors="ignore")

    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")


def citation_label(chunk: Chunk) -> str:
    if chunk.page is None:
        return chunk.source
    return f"{chunk.source}, page {chunk.page}"


def format_sources(results: list[tuple[Chunk, float]]) -> str:
    labels = []
    for chunk, _score in results:
        label = citation_label(chunk)
        if label not in labels:
            labels.append(label)
    return "\n".join(f"- {label}" for label in labels[:5])


def concise_snippet(text: str, max_sentences: int = 3) -> str:
    normalized = " ".join(text.split())
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    snippet = " ".join(sentences[:max_sentences]).strip()
    return snippet or normalized[:700]


def build_prompt(
    question: str,
    results: list[tuple[Chunk, float]],
    history: Optional[list[dict[str, str]]] = None,
) -> str:
    history_text = "\n".join(
        f"{message['role'].title()}: {message['content']}" for message in (history or [])[-6:]
    )
    context = "\n\n".join(
        f"Source: {citation_label(chunk)}, chunk {chunk.index}\n{chunk.text}" for chunk, _score in results
    )
    return f"""You are a helpful AI assistant that answers only from the provided context.

If the answer is not available in the context, say you do not know and suggest what document is needed.
Keep the answer clear, concise, and useful.
Use the conversation history to understand follow-up questions.
Cite sources naturally in the answer, for example: "According to the document, page 12..."

Conversation history:
{history_text}

Context:
{context}

Question:
{question}

Answer:"""


def extractive_answer(question: str, results: list[tuple[Chunk, float]]) -> str:
    if not results:
        return "I could not find relevant information in the indexed documents."

    best_chunk, _score = results[0]
    snippet = concise_snippet(best_chunk.text)
    prefix = "In simple terms, " if "simpler" in question.lower() else ""
    return (
        f"{prefix}according to {citation_label(best_chunk)}:\n\n"
        f"{snippet}"
    )
