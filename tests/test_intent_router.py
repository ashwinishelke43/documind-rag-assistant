import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from intent_router import is_document_request, is_summary_request


def test_pdf_summary_routes_to_document_mode():
    assert is_summary_request("Summarize my uploaded PDF")


def test_important_points_route_to_document_mode():
    assert is_document_request(
        "Give me the important points from the PDF",
        retrieved=[],
    )


def test_unrelated_general_question_stays_general():
    assert not is_document_request(
        "Explain machine learning in simple words",
        retrieved=[{"score": 0.15, "semantic_score": 0.12}],
    )


def test_relevant_retrieval_can_route_to_document_mode():
    assert is_document_request(
        "Explain machine learning",
        retrieved=[{"score": 0.52, "semantic_score": 0.49}],
    )


def test_document_follow_up_uses_previous_mode():
    assert is_document_request(
        "Explain it again",
        retrieved=[],
        last_mode="document",
    )


def test_summarize_unprovided_text_without_pdf_is_general():
    assert not is_document_request(
        "Summarize this paragraph for me",
        retrieved=[],
        has_documents=False,
    )


def test_explicit_pdf_request_without_upload_is_document_mode():
    assert is_document_request(
        "Summarize the uploaded PDF",
        retrieved=[],
        has_documents=False,
    )
