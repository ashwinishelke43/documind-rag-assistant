# DocuMind AI — Conversational RAG Assistant

DocuMind AI is a Streamlit application that lets you upload multiple PDF files, search their contents semantically, and ask questions with page-level source references.

## Features

- Multi-PDF upload and page-aware text extraction.
- Semantic retrieval with `all-MiniLM-L6-v2`.
- Overlapping text chunks with filename and page metadata.
- Optional OpenAI-powered conversational answers with source citations.
- Grounded-answer instruction and a clear missing-information fallback.
- Follow-up context from recent messages.
- Greetings and basic assistant conversation.
- Summaries, key points, study notes, FAQs, quizzes, explanations, and comparisons through natural-language prompts.
- Multiple chat sessions, chat renaming, clearing and deletion.
- Document removal and re-indexing.
- Light, white Streamlit interface.
- Transparent extractive fallback when no API key is configured.
- Basic automated tests.

## Project structure

```text
documind-rag-assistant/
├── app.py
├── document_processor.py
├── rag_engine.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
└── tests/
    ├── __init__.py
    ├── test_document_processor.py
    └── test_rag_engine.py
```

## Setup (Windows PowerShell)

Open PowerShell in the project folder.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Configure generated answers (optional)

1. Copy `.env.example` and rename the copy to `.env`.
2. Add your OpenAI API key to `OPENAI_API_KEY`.
3. Keep `.env` private; it is excluded by `.gitignore`.
4. Run the app again.

Without an API key, DocuMind still extracts, indexes, searches, and displays relevant source passages. It does not pretend that an LLM-generated answer was produced.

## Run

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## Run tests

```powershell
python -m pytest -q
```

Tests use a small fake embedding model and do not download the transformer model.

## Important limitations

- Scanned/image-only PDFs need OCR; this version extracts embedded PDF text.
- Semantic search quality depends on document text quality and the embedding model.
- Hinglish and heavily misspelled queries may retrieve less accurately than clear English queries.
- OpenAI-generated answers require a valid API key and network access.
- Uploaded files and chats currently live in Streamlit session state; persistent database-backed accounts/history are not included.
- Source citations identify retrieved filename and page metadata. Always verify critical information in the original PDF.

## Deployment

For Streamlit Community Cloud or another host:
1. Push the project to a Git repository without `.env`, virtual environments, or private documents.
2. Add `OPENAI_API_KEY` and `OPENAI_MODEL` using the host's secrets/environment settings.
3. Set the app entry point to `app.py`.
4. Ensure the host can install dependencies from `requirements.txt`.


## Troubleshooting: greetings and API rate limits

DocuMind handles common greetings (for example, `hi`, `hello`, and `how are you`) locally, without calling OpenAI. Phrases with polite lead-ins such as `okay, how are you?` are also recognized.

If a normal general-chat request reports `RateLimitError`, the OpenAI account may have reached a request/token rate limit or exhausted its available API quota. Check the API usage and billing/limits for the account associated with the key. ChatGPT subscriptions and OpenAI API billing are separate. Do not paste your API key into chat or commit it to GitHub.

After changing `.env` or Python files, stop Streamlit with `Ctrl+C` in its terminal and restart:

```powershell
python -m streamlit run app.py
```


## Universal PDF support and retrieval improvements

DocuMind is not tied to a sample internship report. Upload any text-based PDF (such as notes, textbooks, research papers, manuals, or reports). Each uploaded file is processed dynamically, and chunks retain the original filename and page number.

Recent improvements:
- Smaller overlapping page-level chunks for more focused retrieval.
- Hybrid retrieval combines sentence embeddings with keyword matching, including broad study requests such as important topics and definitions.
- Old chat messages are no longer mixed into document search queries, preventing unrelated prior messages from polluting retrieval.
- Answers remain grounded in retrieved passages and preserve source-page references.
- If the OpenAI API reaches a rate limit/quota or the key is invalid, DocuMind displays a clear message and still shows retrieved PDF passages when available.

Note: scanned/image-only PDFs may require OCR; this version extracts selectable PDF text. OpenAI-generated explanations require a valid API key with available API usage. ChatGPT subscriptions and OpenAI API billing are separate.
