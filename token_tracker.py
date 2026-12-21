
import csv
from pathlib import Path
from datetime import datetime

LOG_FILE = Path(__file__).parent / "evaluation" / "token_usage.csv"


def estimate_tokens(text):
    """Estimate tokens when exact tokenizer usage is unavailable."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def record_usage(
    input_tokens,
    output_tokens,
    model="unknown",
    input_cost_per_million=None,
    output_cost_per_million=None
):
    """Record token usage and calculate cost when rates are supplied."""

    total_tokens = input_tokens + output_tokens

    if input_cost_per_million is not None and output_cost_per_million is not None:
        estimated_cost = (
            input_tokens * input_cost_per_million
            + output_tokens * output_cost_per_million
        ) / 1_000_000
    else:
        estimated_cost = None

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    file_exists = LOG_FILE.exists()

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "model",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "estimated_cost"
            ])

        writer.writerow([
            datetime.now().isoformat(),
            model,
            input_tokens,
            output_tokens,
            total_tokens,
            estimated_cost if estimated_cost is not None else "not configured"
        ])

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "estimated_cost": estimated_cost
    }
