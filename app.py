"""DocuMind AI — natural chat + grounded PDF tutor."""

from __future__ import annotations

import streamlit as st
from sentence_transformers import SentenceTransformer

from ai_engine import AIEngine, AIServiceError
from config import EMBEDDING_MODEL_NAME, MAX_HISTORY_MESSAGES, OLLAMA_MODEL
from document_processor import process_pdf
from guardrails import check_request
from intent_router import is_document_request, is_summary_request
from rag_engine import RAGEngine
from token_tracker import record_usage

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #ffffff; color: #172033; }
    [data-testid="stSidebar"] {
        background: #f7f8fa;
        border-right: 1px solid #e8ebf0;
    }
    [data-testid="stSidebar"] * { color: #172033; }
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    .dm-title {
        font-size: 2.2rem;
        font-weight: 750;
        letter-spacing: -1px;
        color: #172033;
    }
    .dm-subtitle { color: #697386; font-size: 1rem; }
    .stChatMessage {
        border: 1px solid #edf0f4;
        border-radius: 16px;
        padding: .65rem;
    }
    .stChatInput textarea {
        color: #172033 !important;
        background: #ffffff !important;
    }
    .stButton > button {
        border-radius: 10px;
        border: 1px solid #e1e5eb;
        min-height: 70px;
    }
    .stButton > button:hover { border-color: #aab4c2; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the PDF understanding model...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_rag_engine():
    if st.session_state.get("rag_engine") is None:
        st.session_state.rag_engine = RAGEngine(model=load_embedding_model())
    return st.session_state.rag_engine


def init_state():
    defaults = {
        "messages": [],
        "documents_ready": False,
        "document_names": [],
        "document_chunks": [],
        "rag_engine": None,
        "last_mode": None,
        "last_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def show_sources(sources):
    if not sources:
        return
    grouped = {}
    for item in sources:
        grouped.setdefault(item["source"], [])
        if item["page"] not in grouped[item["source"]]:
            grouped[item["source"]].append(item["page"])

    label = ", ".join(
        f"{name} (pages {', '.join(map(str, sorted(pages)))})"
        for name, pages in grouped.items()
    )
    with st.expander(f"📚 Sources used: {label}", expanded=False):
        for item in sources:
            st.markdown(f"**{item['source']} — Page {item['page']}**")
            excerpt = item.get("text", "")
            if excerpt:
                st.caption(excerpt[:1200] + ("..." if len(excerpt) > 1200 else ""))
            st.divider()


def save_usage(usage):
    if not usage:
        return
    record_usage(
        input_tokens=int(usage.get("input_tokens", 0)),
        output_tokens=int(usage.get("output_tokens", 0)),
        model=str(usage.get("model", OLLAMA_MODEL)),
    )


init_state()
ai = AIEngine()

# Sidebar
with st.sidebar:
    st.markdown("## 🧠 DocuMind AI")
    st.caption("Your knowledge. One intelligent workspace.")

    if st.button("＋ New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.last_mode = None
        st.rerun()

    st.divider()
    st.markdown("### My documents")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload",
        help="You can upload one or more text-based PDFs.",
    )

    if st.button("Process documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one PDF first.")
        else:
            try:
                rag = get_rag_engine()
                all_chunks = []
                document_names = []
                failures = []

                progress = st.progress(0, text="Reading your PDFs...")
                for index, pdf in enumerate(uploaded_files):
                    try:
                        chunks = process_pdf(pdf.getvalue(), pdf.name)
                        if chunks:
                            all_chunks.extend(chunks)
                            document_names.append(pdf.name)
                        else:
                            failures.append(
                                f"{pdf.name}: no selectable text was found. "
                                "This may be a scanned PDF."
                            )
                    except Exception as exc:
                        failures.append(f"{pdf.name}: {exc}")
                    progress.progress(
                        (index + 1) / len(uploaded_files),
                        text=f"Read {index + 1}/{len(uploaded_files)} PDF(s)",
                    )

                if all_chunks:
                    rag.clear_documents()
                    rag.add_documents(all_chunks)
                    st.session_state.document_chunks = all_chunks
                    st.session_state.document_names = document_names
                    st.session_state.documents_ready = True
                    st.success(
                        f"Ready! Read {len(document_names)} PDF(s) and "
                        f"created {len(all_chunks)} searchable sections."
                    )
                else:
                    st.session_state.documents_ready = False
                    st.error("No readable PDF text could be processed.")

                for failure in failures:
                    st.warning(failure)
            except Exception as exc:
                st.error(f"Could not process the PDFs: {exc}")

    if st.session_state.document_names:
        st.caption(
            f"{len(st.session_state.document_names)} PDF(s) ready for questions"
        )
        for name in st.session_state.document_names:
            st.write(f"📄 {name}")

        if st.button("Remove all documents", use_container_width=True):
            if st.session_state.rag_engine is not None:
                st.session_state.rag_engine.clear_documents()
            st.session_state.document_chunks = []
            st.session_state.document_names = []
            st.session_state.documents_ready = False
            st.session_state.last_mode = None
            st.rerun()

    st.divider()
    st.caption("AI model")
    st.write(f"Local model: `{OLLAMA_MODEL}`")
    st.caption("Runs through Ollama on this computer. No OpenAI API key required.")

# Main workspace
st.markdown('<div class="dm-title">DocuMind AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="dm-subtitle">Explore your knowledge through intelligent conversations.</div>',
    unsafe_allow_html=True,
)
st.write("")

if st.session_state.documents_ready:
    c1, c2 = st.columns(2)
    c1.metric("Documents", len(st.session_state.document_names))
    c2.metric("Indexed sections", len(st.session_state.document_chunks))

if not st.session_state.messages:
    st.markdown("### What would you like to understand today?")
    st.write(
        "Chat naturally with DocuMind, or upload PDFs to get clear explanations, "
        "summaries, study notes and cited answers."
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        ask_docs = st.button(
            "📚 Ask your documents\n\nGet an answer from your PDFs",
            use_container_width=True,
        )
    with col2:
        discover = st.button(
            "🔎 Discover information\n\nUnderstand the main ideas",
            use_container_width=True,
        )
    with col3:
        study = st.button(
            "📝 Create study notes\n\nPrepare for revision",
            use_container_width=True,
        )
    suggested_question = None
    if ask_docs:
        suggested_question = "What are the main topics covered in my uploaded documents?"
    elif discover:
        suggested_question = "Give me the most important points from my uploaded PDFs."
    elif study:
        suggested_question = "Create simple study notes from my uploaded PDFs."
else:
    suggested_question = None

# Existing conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

typed_question = st.chat_input("Message DocuMind AI...")
question = suggested_question or typed_question

if question:
    prior_messages = st.session_state.messages[-MAX_HISTORY_MESSAGES:]
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    mode = "assistant"
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking and preparing your answer..."):
                retrieved = []
                if st.session_state.documents_ready and st.session_state.rag_engine:
                    rag = st.session_state.rag_engine
                    contextual_query = rag.build_contextual_query(
                        question,
                        prior_messages,
                    )
                    retrieved = rag.search(
                        contextual_query,
                        top_k=8,
                        threshold=0.17,
                    )

                document_mode = is_document_request(
                    question=question,
                    retrieved=retrieved,
                    history=prior_messages,
                    last_mode=st.session_state.last_mode,
                    has_documents=st.session_state.documents_ready,
                )
                mode = "document" if document_mode else "assistant"
                guardrail = check_request(question, mode=mode)

                if not guardrail["allowed"]:
                    response = guardrail["message"]
                    sources = []
                    usage = {}
                elif document_mode and not st.session_state.documents_ready:
                    response = (
                        "I can answer that from a PDF, but no document is uploaded yet. "
                        "Upload a PDF in the sidebar, or ask me as a general question."
                    )
                    sources = []
                    usage = {}
                elif document_mode and is_summary_request(question):
                    response, sources, usage = ai.summarize_documents(
                        st.session_state.document_chunks,
                        question,
                    )
                elif document_mode:
                    response, sources, usage = ai.answer_from_documents(
                        question,
                        retrieved,
                        prior_messages,
                    )
                else:
                    response, usage = ai.answer_general(
                        question,
                        prior_messages,
                    )
                    sources = []

                save_usage(usage)
                st.markdown(response)
                if sources:
                    show_sources(sources)

                if usage:
                    st.caption(
                        f"Model: {usage.get('model', OLLAMA_MODEL)} · "
                        f"Tokens: {usage.get('total_tokens', 0):,} · "
                        f"Model calls: {usage.get('model_calls', 1)}"
                    )

        except AIServiceError as exc:
            response = f"**AI setup issue:** {exc}"
            sources = []
            st.error(response)
        except Exception as exc:
            response = (
                "Something went wrong while preparing the answer. "
                f"Technical detail: `{type(exc).__name__}: {exc}`"
            )
            sources = []
            st.error(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "sources": sources,
        }
    )
    st.session_state.last_mode = mode
