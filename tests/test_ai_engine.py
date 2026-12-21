import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_engine import AIEngine, AIServiceError


class FakeResponse:
    status_code = 200

    def json(self):
        return {
            "message": {"content": "A clear answer."},
            "prompt_eval_count": 20,
            "eval_count": 10,
        }


class FakeSession:
    def post(self, *args, **kwargs):
        return FakeResponse()


def test_local_chat_returns_answer_and_usage():
    engine = AIEngine(session=FakeSession())
    answer, usage = engine._chat([{"role": "user", "content": "Hi"}])
    assert answer == "A clear answer."
    assert usage["total_tokens"] == 30
    assert usage["model"]


def test_model_404_is_explained():
    class MissingModelResponse:
        status_code = 404
        text = "model not found"

    class MissingModelSession:
        def post(self, *args, **kwargs):
            return MissingModelResponse()

    engine = AIEngine(session=MissingModelSession(), model="qwen3:1.7b")
    try:
        engine._chat([{"role": "user", "content": "Hi"}])
    except AIServiceError as exc:
        assert "ollama pull qwen3:1.7b" in str(exc)
    else:
        raise AssertionError("Expected AIServiceError")


def test_full_document_summary_uses_all_chunks():
    class CountingSession:
        def __init__(self):
            self.calls = 0

        def post(self, *args, **kwargs):
            self.calls += 1
            return FakeResponse()

    session = CountingSession()
    engine = AIEngine(
        session=session,
        context_length=4096,
    )
    chunks = [
        {"text": f"Content about topic {i}. " * 12, "source": "sample.pdf", "page": i + 1}
        for i in range(8)
    ]
    answer, sources, usage = engine.summarize_documents(
        chunks,
        "Summarize the full PDF",
    )
    assert answer.startswith("A clear answer.")
    assert len(sources) == 8
    assert session.calls >= 2
    assert usage["model_calls"] == session.calls


def test_qwen3_request_disables_thinking_and_keeps_model_warm():
    class CapturingSession:
        def __init__(self):
            self.kwargs = None

        def post(self, *args, **kwargs):
            self.kwargs = kwargs
            return FakeResponse()

    session = CapturingSession()
    engine = AIEngine(session=session, model="qwen3:1.7b", context_length=4096)
    engine._chat([{"role": "user", "content": "Explain AI simply."}])

    payload = session.kwargs["json"]
    assert payload["think"] is False
    assert payload["keep_alive"] == "10m"
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 768


def test_non_qwen_model_does_not_receive_qwen_thinking_flag():
    class CapturingSession:
        def __init__(self):
            self.kwargs = None

        def post(self, *args, **kwargs):
            self.kwargs = kwargs
            return FakeResponse()

    session = CapturingSession()
    engine = AIEngine(session=session, model="llama3.2")
    engine._chat([{"role": "user", "content": "Hello"}])
    assert "think" not in session.kwargs["json"]
