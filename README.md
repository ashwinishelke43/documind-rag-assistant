# DocuMind AI
**Your knowledge. One intelligent workspace.**

DocuMind AI is a Streamlit application with two connected capabilities:
1. A natural general-purpose chat assistant.
2. A PDF tutor that retrieves evidence, explains it in simple language, and creates full-document summaries and study materials.

## What is fixed in this version

- Normal questions are sent to a real language model instead of being blocked as off-topic.
- PDF questions receive generated explanations, not raw retrieved paragraphs.
- PDF summaries and important-point requests analyse all extracted chunks through a map/reduce workflow.
- Answers show source filenames and page numbers. Original snippets are hidden in expandable source details.
- Follow-up questions can reuse the previous document context.
- Unsafe requests remain blocked.
- Ollama token usage is logged from the local model response.
- No OpenAI API key is required.

## Requirements

- Windows 10/11
- Python 3.11+ (the original project used Python 3.14; keep your existing environment if its packages work)
- The configured small model has 1.4 GB of model weights; actual RAM use is higher and depends on your system and context length.
- Internet access for the one-time installation/model downloads

## One-time setup

### 1. Install Ollama

Download and install Ollama for Windows:
https://ollama.com/download/windows

Ollama starts a local service on `http://localhost:11434`.

### 2. Download the model

Open PowerShell and run:

```powershell
ollama pull qwen3:1.7b
```

Test the model:

```powershell
ollama run qwen3:1.7b
```

Ask it a test question. Type `/bye` to exit.

### 3. Install Python dependencies

Open PowerShell in this project folder:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The first PDF processing run downloads the `all-MiniLM-L6-v2` embedding model once.

### 4. Start the app

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. After Ollama is installed, you can also use `./run_documind.ps1` from PowerShell to activate/create the environment, check/download the model, install dependencies and launch the app.

## How routing works

- No relevant PDF context: answer as a normal AI conversation.
- User asks to summarise, extract key points, create notes, FAQs or likely exam questions: analyse every extracted PDF chunk, then consolidate the results.
- Relevant PDF evidence is found for a question: generate a simple explanation grounded in those passages.
- Follow-up wording such as "explain it again" can reuse the previous document topic.
- Unsafe instructions are blocked. General chat is not blocked merely because it is unrelated to the uploaded PDF.

## PDF behaviour and citations

- Text is extracted page by page.
- Each chunk retains its original filename and page.
- Ordinary document questions retrieve relevant chunks and generate an explanation.
- Whole-document tasks use a map/reduce process over all chunks rather than just the top few search results.
- Raw source passages are not used as the visible answer. They are available inside an expandable Sources section.

Scanned/image-only PDFs may not contain extractable text. OCR is not included in this version; such PDFs will be reported as having no selectable text.

## Evaluation

Run:

```powershell
pytest -q
python evaluator.py
```

The evaluator checks safety and routing categories. It does **not** claim to measure the factual quality of a running language model. For that, evaluate the app with a known PDF and compare answers against its actual pages.

## Configuration

Copy `.env.example` to `.env` only if you need to change local model settings. The default works without a key:

```text
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_TIMEOUT_SECONDS=240
OLLAMA_CONTEXT_LENGTH=8192
```

## Important limitations

- A 1.7B local model is a compact model selected to reduce memory pressure on an 8 GB laptop. Response quality and speed will be below larger cloud models.
- If a PDF is very long, full-document analysis requires multiple local model calls and can take longer.
- The app requires Ollama to be running for generated chat answers.
- No app can reliably answer details that are absent from a PDF; DocuMind should say when the evidence is missing.

## Privacy and cost

The configured model runs locally through Ollama. Prompts and PDF text are sent to the local Ollama service, not to OpenAI. Local inference has no per-token API charge, but uses your computer's RAM/CPU and storage.


## Local model performance settings

The Qwen3 Ollama requests disable reasoning using Ollama's API-level `think: false`
field (not a prompt-only instruction). The default context length is 4096 tokens,
the model is kept loaded for 10 minutes between requests, and responses are capped
at 768 generated tokens by default. The request timeout is 480 seconds to allow
longer full-document analysis on CPU-only laptops.

These defaults can be overridden in `.env`:
- `OLLAMA_CONTEXT_LENGTH`
- `OLLAMA_KEEP_ALIVE`
- `OLLAMA_NUM_PREDICT`
- `OLLAMA_TIMEOUT_SECONDS`
