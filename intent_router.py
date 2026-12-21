"""Natural-language routing between general chat and uploaded-document tasks."""

import re
from typing import Any


SUMMARY_CUES = (
    "summarize", "summarise", "summary", "important point", "important points",
    "key point", "key points", "main point", "main points", "main topic",
    "main topics", "study notes", "make notes", "create notes", "revision notes",
    "possible questions", "questions can come", "exam questions", "generate faq",
    "create faq", "make a quiz", "generate a quiz", "quiz from", "overview of",
    "explain this pdf", "explain the pdf", "explain this document",
    "explain the whole document", "tell me about this document",
)

DOCUMENT_CUES = (
    "pdf", "document", "uploaded file", "uploaded document", "my file",
    "my notes", "this chapter", "these notes", "according to the document",
    "from the document", "from the pdf", "in the pdf", "in this file",
    "based on the file", "uploaded documents",
)

FOLLOW_UP_CUES = (
    "this", "that", "it", "these", "those", "again", "same topic",
    "explain more", "tell me more", "make it short", "in simple words",
)


def is_summary_request(question: str) -> bool:
    text = question.lower()
    return any(cue in text for cue in SUMMARY_CUES)


def is_document_request(
    question: str,
    retrieved: list[dict[str, Any]] | None,
    history: list[dict[str, str]] | None = None,
    last_mode: str | None = None,
    has_documents: bool = True,
) -> bool:
    """Infer document intent; safe general questions remain ordinary AI chat."""
    if any(cue in question.lower() for cue in DOCUMENT_CUES):
        return True

    if is_summary_request(question) and (has_documents or last_mode == "document"):
        return True

    normalized = question.lower().strip()
    if last_mode == "document" and any(
        re.search(rf"\b{re.escape(cue)}\b", normalized)
        for cue in FOLLOW_UP_CUES
    ):
        return True

    if retrieved:
        best = max(float(item.get("score", 0)) for item in retrieved)
        semantic = max(float(item.get("semantic_score", 0)) for item in retrieved)
        # Semantic similarity must be meaningful; a lone keyword hit is not enough.
        if best >= 0.34 and semantic >= 0.30:
            return True

    return False
