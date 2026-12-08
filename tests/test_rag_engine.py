import numpy as np

from rag_engine import RAGEngine, MISSING_INFO, is_small_talk, is_general_chat


class FakeModel:
    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append([
                float("credit" in lower or "loan" in lower),
                float("interest" in lower or "rate" in lower),
                float("garden" in lower),
            ])
        return np.array(vectors, dtype=float)


def test_add_and_search_documents():
    engine = RAGEngine(model=FakeModel())
    engine.add_documents([
        {"text": "Credit loan interest rate information", "source": "a.pdf", "page": 2},
        {"text": "Garden plants and soil", "source": "b.pdf", "page": 1},
    ])
    results = engine.search("credit loan", top_k=2, threshold=0.1)
    assert results
    assert results[0]["source"] == "a.pdf"
    assert results[0]["page"] == 2


def test_remove_document_rebuilds_index():
    engine = RAGEngine(model=FakeModel())
    engine.add_documents([
        {"text": "Credit loan details", "source": "a.pdf", "page": 1},
        {"text": "Garden plants", "source": "b.pdf", "page": 1},
    ])
    engine.remove_document("a.pdf")
    assert len(engine.documents) == 1
    assert engine.documents[0]["source"] == "b.pdf"


def test_empty_results_return_missing_information():
    engine = RAGEngine(model=FakeModel())
    answer, sources = engine.generate_answer("unknown", [])
    assert answer == MISSING_INFO
    assert sources == []


def test_small_talk_detection():
    assert is_small_talk("Hello!")
    assert is_small_talk("How are you?")
    assert is_small_talk("okay how are you")
    assert is_small_talk("Okay, how are you?")
    assert is_small_talk("hey, how are you!")
    assert not is_small_talk("Explain AWS data engineering")


def test_general_chat_detection():
    assert is_general_chat("Tell me a joke")
    assert not is_general_chat("Summarize my PDF")


def test_broad_topic_request_finds_document_structure_terms():
    engine = RAGEngine(model=FakeModel())
    engine.add_documents([
        {"text": "Introduction objectives and architecture of the system", "source": "any.pdf", "page": 2},
        {"text": "Thankyou for your attention", "source": "any.pdf", "page": 20},
    ])
    results = engine.search("give me important topics and definitions from uploaded document", top_k=2, threshold=0.05)
    assert results
    assert results[0]["page"] == 2


def test_retrieval_query_does_not_include_old_chat_noise():
    query = RAGEngine.build_contextual_query(
        "Explain the architecture", [{"role": "assistant", "content": "Thankyou !!!!"}]
    )
    assert query == "Explain the architecture"
