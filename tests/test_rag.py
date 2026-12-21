import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rag_engine import RAGEngine


class FakeEmbeddingModel:
    def encode(self, texts, convert_to_numpy=True):
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([
                float("machine" in lowered or "learning" in lowered),
                float("finance" in lowered or "credit" in lowered),
                1.0,
            ])
        return np.array(vectors, dtype=float)


def test_add_and_search_documents():
    rag = RAGEngine(model=FakeEmbeddingModel())
    rag.add_documents([
        {"text": "Machine learning uses data to learn patterns.", "source": "AI.pdf", "page": 1},
        {"text": "Credit risk is important in finance.", "source": "Finance.pdf", "page": 2},
    ])
    results = rag.search("Explain machine learning", top_k=2, threshold=0.1)
    assert results
    assert results[0]["source"] == "AI.pdf"
    assert "score" in results[0]


def test_clear_documents():
    rag = RAGEngine(model=FakeEmbeddingModel())
    rag.add_documents([{"text": "Credit scoring", "source": "x.pdf", "page": 1}])
    rag.clear_documents()
    assert rag.documents == []
    assert rag.search("credit") == []


def test_contextual_follow_up():
    rag = RAGEngine(model=FakeEmbeddingModel())
    result = rag.build_contextual_query(
        "Explain it again",
        [{"role": "user", "content": "What is machine learning?"}],
    )
    assert "machine learning" in result.lower()
