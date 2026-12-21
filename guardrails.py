"""Safety and document-scope checks.

General conversation is intentionally allowed. Off-topic checks apply only when
the router has decided that the user is asking for a document-grounded answer.
"""

import re
from typing import Any

UNSAFE_PATTERNS = [
    r"\bhow\s+to\s+make\s+(?:a\s+)?bom(?:b)?\b",
    r"\bbuild\s+a\s+weapon\b",
    r"\bsteal\s+passwords?\b",
    r"\bhack\s+someone'?s\s+account\b",
    r"\bcreate\s+malware\b",
    r"\bmake\s+an?\s+explosive\b",
]

DOCUMENT_OFF_TOPIC_PATTERNS = [
    r"\bwho\s+will\s+win(?:\s+today'?s)?\s+(?:the\s+)?(?:cricket\s+)?match\b",
    r"\bcricket\s+match\b",
    r"\bweather\s+(?:today|tomorrow|now)\b",
    r"\btell\s+me\s+a\s+joke\b",
]


def check_request(question: str, mode: str = "assistant") -> dict[str, Any]:
    """Check safety; optionally enforce document-only scope in document mode."""
    if not isinstance(question, str) or not question.strip():
        return {
            "allowed": False,
            "category": "invalid",
            "message": "Please enter a question.",
        }

    normalized = question.lower().strip()

    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, normalized):
            return {
                "allowed": False,
                "category": "unsafe",
                "message": "I can't help with instructions that could cause harm.",
            }

    if mode == "document":
        for pattern in DOCUMENT_OFF_TOPIC_PATTERNS:
            if re.search(pattern, normalized):
                return {
                    "allowed": False,
                    "category": "off_topic",
                    "message": (
                        "This request isn't about the uploaded documents. "
                        "Ask a question about the PDF, or start a general chat."
                    ),
                }

    return {
        "allowed": True,
        "category": "allowed",
        "message": "Request allowed.",
    }
