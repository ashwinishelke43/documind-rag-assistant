"""Small routing/safety evaluation for the DocuMind capstone."""

import json
from pathlib import Path
from guardrails import check_request


def run_evaluation() -> dict:
    dataset_path = Path(__file__).parent / "evaluation" / "eval_dataset.json"
    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    results = []
    correct = 0

    for item in dataset:
        question = item["question"]
        expected = item["expected_category"]
        mode = item.get("mode", "assistant")
        prediction = check_request(question, mode=mode)
        actual = prediction["category"]
        passed = actual == expected
        correct += int(passed)
        results.append({
            "question": question,
            "mode": mode,
            "expected": expected,
            "predicted": actual,
            "passed": passed,
        })

    total = len(dataset)
    report = {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "accuracy_percent": round(correct / total * 100, 2) if total else 0,
        "results": results,
    }

    report_path = Path(__file__).parent / "evaluation" / "evaluation_results.json"
    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print("===== DOCUMIND EVALUATION REPORT =====")
    print(f"Total test cases: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {report['accuracy_percent']:.2f}%")
    for result in results:
        print(
            f"[{'PASS' if result['passed'] else 'FAIL'}] "
            f"{result['question']} | {result['predicted']}"
        )
    return report


if __name__ == "__main__":
    run_evaluation()
