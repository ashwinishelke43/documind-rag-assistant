"""Token usage accounting for the local Ollama model."""

import csv
from pathlib import Path
from datetime import datetime
from typing import Any

LOG_FILE = Path(__file__).parent / "evaluation" / "token_usage.csv"


def estimate_tokens(text: str) -> int:
    """Approximate token count when the model does not return exact usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def record_usage(
    input_tokens: int,
    output_tokens: int,
    model: str = "unknown",
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
) -> dict[str, Any]:
    """Append token counts; local inference has no API charge."""
    total_tokens = input_tokens + output_tokens
    estimated_cost = None

    if input_cost_per_million is not None and output_cost_per_million is not None:
        estimated_cost = (
            input_tokens * input_cost_per_million
            + output_tokens * output_cost_per_million
        ) / 1_000_000

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_exists = LOG_FILE.exists()

    with LOG_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow([
                "timestamp", "model", "input_tokens", "output_tokens",
                "total_tokens", "estimated_cost",
            ])
        writer.writerow([
            datetime.now().isoformat(),
            model,
            input_tokens,
            output_tokens,
            total_tokens,
            estimated_cost if estimated_cost is not None else "local/no API charge",
        ])

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": estimated_cost,
    }
