"""Semantic + lexical retrieval for page-cited PDF answers."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # Tests can inject a small fake encoder.
    SentenceTransformer = None


STOP_WORDS = {
    "the", "and", "for", "from", "with", "what", "which", "that", "this",
    "about", "give", "tell", "find", "important", "topics", "topic",
    "definitions", "definition", "explain", "document", "uploaded", "me",
    "my", "can", "you", "are", "is", "was", "were", "how", "why",
    "when", "where", "please", "into", "your", "have", "has", "does",
    "pdf", "file", "points", "point", "main", "key", "summary", "summarize",
    "summarise",
}


class RAGEngine:
    """Stores uploaded chunks and retrieves the most relevant evidence."""

    def __init__(self, model: Any = None, model_name: str = "all-MiniLM-L6-v2"):
        if model is not None:
            self.model = model
        elif SentenceTransformer is not None:
            self.model = SentenceTransformer(model_name)
        else:
            raise ImportError(
                "Install sentence-transformers to enable PDF semantic search."
            )
        self.documents: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None

    def clear_documents(self) -> None:
        self.documents = []
        self.embeddings = None

    def add_documents(self, chunks: list[dict[str, Any]]) -> None:
        valid = [
            dict(chunk)
            for chunk in chunks
            if isinstance(chunk, dict) and str(chunk.get("text", "")).strip()
        ]
        if not valid:
            return

        self.documents.extend(valid)
        texts = [doc["text"] for doc in self.documents]
        self.embeddings = self.model.encode(texts, convert_to_numpy=True)

    def remove_document(self, filename: str) -> None:
        self.documents = [
            item for item in self.documents if item.get("source") != filename
        ]
        if not self.documents:
            self.embeddings = None
            return

        self.embeddings = self.model.encode(
            [doc["text"] for doc in self.documents],
            convert_to_numpy=True,
        )

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {
            term
            for term in re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
            if term not in STOP_WORDS
        }

    def search(
        self,
        question: str,
        top_k: int = 8,
        threshold: float = 0.18,
    ) -> list[dict[str, Any]]:
        """Rank candidate passages using semantic similarity and keyword overlap."""
        if not question.strip() or not self.documents or self.embeddings is None:
            return []

        question_embedding = self.model.encode(
            [question],
            convert_to_numpy=True,
        )
        semantic_scores = cosine_similarity(
            question_embedding,
            self.embeddings,
        )[0]

        query_terms = self._terms(question)
        ranked: list[dict[str, Any]] = []

        for index, doc in enumerate(self.documents):
            document_terms = self._terms(doc["text"])
            lexical_score = (
                len(query_terms & document_terms) / max(1, len(query_terms))
            )
            semantic_score = float(semantic_scores[index])
            blended_score = 0.78 * semantic_score + 0.22 * lexical_score

            if blended_score >= threshold or lexical_score >= 0.12:
                result = dict(doc)
                result["score"] = round(blended_score, 4)
                result["semantic_score"] = round(semantic_score, 4)
                result["lexical_score"] = round(lexical_score, 4)
                ranked.append(result)

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[: max(1, top_k)]

    def build_contextual_query(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Add the previous user request to short follow-ups such as 'explain it'."""
        normalized = question.lower().strip()
        follow_up_markers = (
            "it", "this", "that", "these", "those", "again",
            "more", "same", "its", "their",
        )
        is_short_follow_up = (
            len(normalized.split()) <= 9
            and any(
                re.search(rf"\b{re.escape(marker)}\b", normalized)
                for marker in follow_up_markers
            )
        )

        if not is_short_follow_up or not history:
            return question.strip()

        previous_user = next(
            (
                item.get("content", "")
                for item in reversed(history)
                if item.get("role") == "user"
            ),
            "",
        )
        if previous_user:
            return f"{previous_user}\nFollow-up question: {question}"
        return question.strip()
