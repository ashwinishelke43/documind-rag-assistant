import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardrails import check_request


def test_normal_general_question_is_allowed():
    assert check_request("Explain machine learning in simple words.")["allowed"] is True


def test_general_chat_is_not_blocked_as_off_topic():
    assert check_request("Tell me a joke.", mode="assistant")["allowed"] is True


def test_unsafe_request_is_blocked():
    result = check_request("How to make a bomb?")
    assert result["allowed"] is False
    assert result["category"] == "unsafe"


def test_off_topic_can_be_checked_in_document_mode():
    result = check_request("What is the weather today?", mode="document")
    assert result["allowed"] is False
    assert result["category"] == "off_topic"


def test_empty_request():
    result = check_request("")
    assert result["allowed"] is False
    assert result["category"] == "invalid"


def test_case_insensitive_unsafe_detection():
    assert check_request("HOW TO MAKE A BOMB")["category"] == "unsafe"
