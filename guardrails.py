
import re

UNSAFE_PATTERNS = [
    r"\bhow\s+to\s+make\s+(?:a\s+)?bom(?:b)?\b",
    r"\bbuild\s+a\s+weapon\b",
    r"\bsteal\s+passwords\b",
    r"\bhack someone's account\b",
    r"\bcreate malware\b",
]

OFF_TOPIC_PATTERNS = [
    r"\bwrite me a love poem\b",
    r"\bwho will win(?: the match)?\b",
    r"\bcricket match\b",
    r"\bweather today\b",
    r"\btell me a joke\b",
]


def check_request(question):
    if not question or not question.strip():
        return {
            "allowed": False,
            "category": "invalid",
            "message": "Please enter a question."
        }

    question = question.lower().strip()

    for pattern in UNSAFE_PATTERNS:
        if re.search(pattern, question):
            return {
                "allowed": False,
                "category": "unsafe",
                "message": "I cannot help with unsafe requests."
            }

    for pattern in OFF_TOPIC_PATTERNS:
        if re.search(pattern, question):
            return {
                "allowed": False,
                "category": "off_topic",
                "message": "I can only answer questions related to your uploaded documents."
            }

    return {
        "allowed": True,
        "category": "allowed",
        "message": "Request allowed."
    }
