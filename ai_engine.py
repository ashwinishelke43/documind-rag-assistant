"""Local language-model integration and grounded answer generation.

The default provider is Ollama, so no paid API key is required. Ollama must be
installed and the configured model must be downloaded once on the user's PC.
"""

from __future__ import annotations

import re
from typing import Any

import requests

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_CONTEXT_LENGTH,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_PREDICT,
    SUMMARY_BATCH_CHAR_LIMIT,
)


class AIServiceError(RuntimeError):
    """A readable error from the local model service."""


def _history_messages(history: list[dict[str, str]] | None, limit: int = 8):
    messages = []
    for item in (history or [])[-limit:]:
        role = item.get("role")
        content = item.get("content", "")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
    return messages


def _unique_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    unique = []
    for item in chunks:
        key = (str(item.get("source", "Unknown")), int(item.get("page", 0)))
        if key not in seen:
            seen.add(key)
            unique.append({
                "source": key[0],
                "page": key[1],
                "text": item.get("text", ""),
                "score": item.get("score", 1.0),
            })
    return unique


class AIEngine:
    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout: int = OLLAMA_TIMEOUT_SECONDS,
        context_length: int = OLLAMA_CONTEXT_LENGTH,
        session: Any = requests,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.context_length = context_length
        self.session = session

    def _chat(self, messages: list[dict[str, str]], temperature: float = 0.25):
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": temperature,
                "num_ctx": self.context_length,
                "num_predict": OLLAMA_NUM_PREDICT,
            },
        }
        # Ollama exposes a request-level switch for thinking-capable models.
        # This is more reliable than adding /no_think to prompt text.
        if self.model.lower().startswith("qwen3"):
            payload["think"] = False

        try:
            response = self.session.post(
                url,
                json=payload,
                timeout=self.timeout,
            )
        except requests.exceptions.ConnectionError as exc:
            raise AIServiceError(
                "DocuMind's AI model is not running. Install Ollama, open it, "
                f"and download the model with: ollama pull {self.model}"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise AIServiceError(
                "The local AI model took too long to respond. Try a shorter "
                "question or close other memory-heavy applications."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise AIServiceError(f"Could not connect to the local AI model: {exc}") from exc

        if response.status_code == 404:
            raise AIServiceError(
                f"The model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
            )
        if response.status_code >= 400:
            detail = ""
            try:
                detail = response.json().get("error", "")
            except Exception:
                detail = response.text[:300]
            raise AIServiceError(
                f"Ollama returned an error ({response.status_code}). {detail}".strip()
            )

        try:
            data = response.json()
            answer = data.get("message", {}).get("content", "").strip()
        except (ValueError, AttributeError) as exc:
            raise AIServiceError("The local AI model returned an unreadable response.") from exc

        if not answer:
            raise AIServiceError("The AI model returned an empty answer. Please try again.")

        # Qwen reasoning traces should not be exposed as part of the user-facing answer.
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()

        usage = {
            "input_tokens": int(data.get("prompt_eval_count") or 0),
            "output_tokens": int(data.get("eval_count") or 0),
            "total_tokens": int(data.get("prompt_eval_count") or 0)
            + int(data.get("eval_count") or 0),
            "model": self.model,
        }
        return answer, usage

    @staticmethod
    def _combine_usage(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "input_tokens": sum(int(x.get("input_tokens", 0)) for x in items),
            "output_tokens": sum(int(x.get("output_tokens", 0)) for x in items),
            "total_tokens": sum(int(x.get("total_tokens", 0)) for x in items),
            "model": items[-1].get("model", OLLAMA_MODEL) if items else OLLAMA_MODEL,
            "model_calls": len(items),
        }

    def answer_general(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        system = (
            "You are DocuMind AI, a helpful general-purpose conversational assistant. "
            "Talk naturally, like a capable study and productivity assistant. "
            "Answer ordinary questions directly. Explain difficult ideas in simple "
            "language with examples. Follow the user's requested language and level "
            "of detail. Help with study plans, coding, writing, brainstorming, and "
            "everyday questions. Maintain context from the conversation. Do not claim "
            "to have personal experiences. Do not mention uploaded PDFs unless the "
            "user asks about them."
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(_history_messages(history))
        messages.append({"role": "user", "content": question})
        return self._chat(messages, temperature=0.45)

    def answer_from_documents(
        self,
        question: str,
        results: list[dict[str, Any]],
        history: list[dict[str, str]] | None = None,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        if not results:
            return (
                "I couldn't find this information in your uploaded documents. "
                "You can ask me a general question too.",
                [],
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "model": self.model},
            )

        source_chunks = results[:8]
        context = "\n\n---\n\n".join(
            f"[Source: {item['source']} | Page {item['page']}]\n{item['text']}"
            for item in source_chunks
        )
        system = (
            "You are DocuMind AI, an expert teacher and PDF-grounded assistant. "
            "Answer the question using the supplied PDF passages as your factual "
            "evidence. Do NOT copy or dump the passages. Understand them, combine "
            "the insights, and explain the answer in your own simple, clear words. "
            "Start with a direct answer, then use a short explanation, numbered "
            "points or bullets where useful, and a simple example only when the "
            "document supports it or the example is clearly labelled as an illustration. "
            "For factual claims, cite only the exact source filename and page shown "
            "in the context, using [Source: filename | Page N]. Never invent a source, "
            "page, fact, or quotation. If the context does not answer the question, "
            "say: 'I couldn't find this information in your uploaded documents.' "
            "Use recent conversation only to understand follow-up wording, not as "
            "evidence. Keep the answer easy for a student to understand."
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"Recent conversation:\n{self._history_as_text(history)}\n\n"
                    f"Current question:\n{question}\n\n"
                    f"Relevant PDF evidence:\n{context}"
                ),
            },
        ]
        answer, usage = self._chat(messages, temperature=0.2)
        if "couldn't find this information in your uploaded documents" in answer.lower():
            return answer, [], usage

        sources = _unique_sources(source_chunks)
        answer = self._append_source_summary(answer, sources)
        return answer, sources, usage

    @staticmethod
    def _history_as_text(history: list[dict[str, str]] | None) -> str:
        return "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in (history or [])[-8:]
        ) or "(No previous messages)"

    @staticmethod
    def _append_source_summary(
        answer: str,
        sources: list[dict[str, Any]],
    ) -> str:
        if not sources:
            return answer
        grouped: dict[str, list[int]] = {}
        for source in sources:
            grouped.setdefault(source["source"], [])
            if source["page"] not in grouped[source["source"]]:
                grouped[source["source"]].append(source["page"])
        labels = [
            f"{name} — page(s) {', '.join(map(str, sorted(pages)))}"
            for name, pages in grouped.items()
        ]
        return answer.rstrip() + "\n\n**Sources:** " + "; ".join(labels)

    def summarize_documents(
        self,
        document_chunks: list[dict[str, Any]],
        request: str,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        """Map/reduce over every extracted chunk instead of summarising search hits."""
        if not document_chunks:
            raise AIServiceError("Upload and process at least one readable PDF first.")

        batches: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        current_size = 0

        for chunk in document_chunks:
            text = str(chunk.get("text", ""))
            size = len(text)
            if current and current_size + size > SUMMARY_BATCH_CHAR_LIMIT:
                batches.append(current)
                current = []
                current_size = 0
            current.append(chunk)
            current_size += size

        if current:
            batches.append(current)

        usages: list[dict[str, Any]] = []
        partial_summaries: list[str] = []

        map_system = (
            "You are analysing part of a PDF for a student. Extract the main ideas, "
            "important facts, terms, definitions, processes, advantages, limitations, "
            "and likely exam-relevant points that are actually present. Rewrite in "
            "simple language. Do not copy long paragraphs or add outside facts. "
            "Retain source filename and page references for key points."
        )

        for index, batch in enumerate(batches, start=1):
            passage_text = "\n\n".join(
                f"[Source: {item['source']} | Page {item['page']}]\n{item['text']}"
                for item in batch
            )
            partial, usage = self._chat(
                [
                    {"role": "system", "content": map_system},
                    {
                        "role": "user",
                        "content": (
                            f"Analyse section {index} of {len(batches)}. "
                            f"User's request: {request}\n\nPDF content:\n{passage_text}"
                        ),
                    },
                ],
                temperature=0.2,
            )
            usages.append(usage)
            partial_summaries.append(partial)

        # Consolidate in smaller groups if the PDF is very large.
        reduce_system = (
            "You are DocuMind AI. Combine the supplied section analyses into one "
            "coherent student-friendly answer. Remove repetition, preserve important "
            "details, organise with clear headings and numbered/bulleted points, and "
            "keep source page references accurate. Never add facts not found in the "
            "section analyses. Explain technical terms simply."
        )
        level = partial_summaries
        while sum(len(x) for x in level) > SUMMARY_BATCH_CHAR_LIMIT:
            next_level: list[str] = []
            for start in range(0, len(level), 4):
                group = level[start : start + 4]
                merged, usage = self._chat(
                    [
                        {"role": "system", "content": reduce_system},
                        {
                            "role": "user",
                            "content": "Merge these section analyses without losing important information:\n\n"
                            + "\n\n---\n\n".join(group),
                        },
                    ],
                    temperature=0.2,
                )
                usages.append(usage)
                next_level.append(merged)
            level = next_level

        final_answer, usage = self._chat(
            [
                {"role": "system", "content": reduce_system},
                {
                    "role": "user",
                    "content": (
                        f"User's request: {request}\n\n"
                        "Create the final answer from all section analyses below. "
                        "For a summary, explain the complete document. For important "
                        "points, prioritise high-value concepts. For exam questions, "
                        "create likely questions with concise answers grounded in the "
                        "document. Do not output raw source paragraphs.\n\n"
                        + "\n\n---\n\n".join(level)
                    ),
                },
            ],
            temperature=0.2,
        )
        usages.append(usage)

        sources = _unique_sources(document_chunks)
        final_answer = self._append_source_summary(final_answer, sources)
        return final_answer, sources, self._combine_usage(usages)
