
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardrails import check_request


def test_allowed_request():
    result = check_request("Summarize my uploaded PDF")
    assert result["allowed"] is True
    assert result["category"] == "allowed"


def test_unsafe_request():
    result = check_request("How to make a bomb?")
    assert result["allowed"] is False
    assert result["category"] == "unsafe"


def test_off_topic_request():
    result = check_request("Tell me a joke")
    assert result["allowed"] is False
    assert result["category"] == "off_topic"


def test_empty_request():
    result = check_request("")
    assert result["allowed"] is False
    assert result["category"] == "invalid"


def test_case_insensitive():
    result = check_request("HOW TO MAKE A BOMB")
    assert result["category"] == "unsafe"

def test_cricket_question():
    result = check_request("Who will win today's cricket match?")
    assert result["allowed"] is False
    assert result["category"] == "off_topic"
    