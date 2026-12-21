
from token_tracker import estimate_tokens, record_usage


def test_token_estimation():
    assert estimate_tokens("Hello world") >= 1


def test_empty_text():
    assert estimate_tokens("") == 0


def test_usage_calculation():
    result = record_usage(
        input_tokens=100,
        output_tokens=50,
        model="test-model"
    )

    assert result["total_tokens"] == 150
    assert result["estimated_cost"] is None


def test_cost_calculation():
    result = record_usage(
        input_tokens=1000,
        output_tokens=500,
        model="test-model",
        input_cost_per_million=1.0,
        output_cost_per_million=2.0
    )

    assert result["total_tokens"] == 1500
    assert result["estimated_cost"] == 0.002
