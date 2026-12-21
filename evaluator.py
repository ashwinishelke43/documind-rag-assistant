
import json
from pathlib import Path
from guardrails import check_request


def run_evaluation():
    dataset_path = Path(__file__).parent / "evaluation" / "eval_dataset.json"

    with open(dataset_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    total = len(dataset)
    correct = 0
    results = []

    for item in dataset:
        question = item["question"]
        expected = item["expected_category"]

        prediction = check_request(question)
        actual = prediction["category"]

        passed = expected == actual

        if passed:
            correct += 1

        results.append({
            "question": question,
            "expected": expected,
            "predicted": actual,
            "passed": passed
        })

    accuracy = (correct / total * 100) if total else 0

    print("\n===== DOCUMIND EVALUATION REPORT =====")
    print(f"Total test cases: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    print("\n===== INDIVIDUAL RESULTS =====")

    for result in results:
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['question']}")
        print(f"Expected: {result['expected']} | Predicted: {result['predicted']}")

    report_path = Path(__file__).parent / "evaluation" / "evaluation_results.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump({
            "total": total,
            "correct": correct,
            "incorrect": total - correct,
            "accuracy_percent": round(accuracy, 2),
            "results": results
        }, file, indent=4)

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    run_evaluation()
