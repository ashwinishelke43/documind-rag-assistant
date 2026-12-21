import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from token_tracker import estimate_tokens


def test_token_estimation_returns_positive_for_text():
    assert estimate_tokens("Hello world") >= 1


def test_empty_text_is_zero():
    assert estimate_tokens("") == 0
