import os
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from document_processor import process_pdf
from rag_engine import RAGEngine, is_small_talk, is_general_chat, small_talk_response

load_dotenv()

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
    [data-testid="stSidebar"] { background: #f7f8fa; border-right: 1px solid #e8ebf0; }
    [data-testid="stSidebar"] * { color: #172033; }
    .block-container { max-width: 1100px; padding-top: 2rem; padding-bottom: 5rem; }
    .dm-title { font-size: 2.25rem; font-weight: 750; letter-spacing: -1px; color: #172033; }
    .dm-subtitle { color: #697386; font-size: 1rem; margin-top: .25rem; }
    .stChatMessage { border: 1px solid #edf0f4; border-radius: 16px; padding: .65rem; }
    .stChatInput textarea { color: #172033 !important; background: #fff !important; }
    .stButton > button { border-radius: 10px; border: 1px solid #e1e5eb; }
    .stButton > button:hover { border-color: #aab4c2; color: #172033; }
    [data-testid="stMetric"] { background: #f8fafc; padding: 12px; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_rag_engine():
    return RAGEngine()


rag = load_rag_engine()


def init_state():
    defaults = {
        "chats": [],
        "active_chat_id": None,
        "documents_ready": False,
        "document_names": [],
        "document_bytes": {},
        "processed_chunks": 0,
        "last_question": None,
        "last_response": None,
        "last_sources": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if not st.session_state.chats:
        create_chat()


def create_chat():
    chat = {
        "id": str(uuid.uuid4()),
        "title": "New chat",
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "messages": [],
    }
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat["id"]


def active_chat():
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    if st.session_state.chats:
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]
        return st.session_state.chats[0]
    create_chat()
    return st.session_state.chats[0]


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"📚 Sources used ({len(sources)})", expanded=False):
        for item in sources:
            st.markdown(f"**Source: {item['source']} | Page {item['page']}**")
            st.write(item["text"])
            st.caption(f"Relevance: {item.get('score', 0):.3f}")
            st.divider()


init_state()
chat = active_chat()

# Sidebar: conversations and document library
with st.sidebar:
    st.markdown("## 🧠 DocuMind AI")
    st.caption("Your knowledge. One intelligent workspace.")
    if st.button("＋  New chat", use_container_width=True, type="primary"):
        create_chat()
        st.rerun()

    st.markdown("### Recent chats")
    for item in st.session_state.chats:
        label = item["title"] or "New chat"
        if len(label) > 27:
            label = label[:24] + "..."
        if st.button(f"💬  {label}", key=f"open_{item['id']}", use_container_width=True):
            st.session_state.active_chat_id = item["id"]
            st.rerun()

    with st.expander("Manage current chat", expanded=False):
        new_title = st.text_input("Chat name", value=chat["title"], key=f"title_{chat['id']}")
        if st.button("Save chat name", key=f"rename_{chat['id']}", use_container_width=True):
            chat["title"] = new_title.strip() or "New chat"
            st.rerun()
        if st.button("Clear messages", key=f"clear_{chat['id']}", use_container_width=True):
            chat["messages"] = []
            st.rerun()
        if st.button("Delete this chat", key=f"delete_{chat['id']}", use_container_width=True):
            st.session_state.chats = [c for c in st.session_state.chats if c["id"] != chat["id"]]
            if not st.session_state.chats:
                create_chat()
            else:
                st.session_state.active_chat_id = st.session_state.chats[0]["id"]
            st.rerun()

    st.divider()
    st.markdown("### My documents")
    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload",
        help="You can upload multiple PDFs in one session.",
    )
    if st.button("Process documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one PDF first.")
        else:
            combined_chunks = []
            stored_bytes = {}
            failures = []
            progress = st.progress(0, text="Preparing documents...")
            for index, pdf in enumerate(uploaded_files):
                try:
                    raw = pdf.getvalue()
                    chunks = process_pdf(raw, pdf.name)
                    if not chunks:
                        failures.append(f"{pdf.name}: no readable text found")
                    else:
                        combined_chunks.extend(chunks)
                        stored_bytes[pdf.name] = raw
                except Exception as exc:
                    failures.append(f"{pdf.name}: {exc}")
                progress.progress((index + 1) / len(uploaded_files), text=f"Processed {index + 1}/{len(uploaded_files)}")
            if combined_chunks:
                rag.clear_documents()
                rag.add_documents(combined_chunks)
                st.session_state.document_bytes = stored_bytes
                st.session_state.document_names = list(stored_bytes.keys())
                st.session_state.documents_ready = True
                st.session_state.processed_chunks = len(combined_chunks)
                st.success(f"Ready: {len(stored_bytes)} PDF(s), {len(combined_chunks)} text chunks.")
            for failure in failures:
                st.warning(failure)

    if st.session_state.document_names:
        st.caption(f"{len(st.session_state.document_names)} document(s) indexed")
        for doc_name in list(st.session_state.document_names):
            col_a, col_b = st.columns([5, 1])
            with col_a:
                st.caption(f"📄 {doc_name}")
            with col_b:
                if st.button("✕", key=f"remove_{doc_name}", help=f"Remove {doc_name}"):
                    rag.remove_document(doc_name)
                    st.session_state.document_names.remove(doc_name)
                    st.session_state.document_bytes.pop(doc_name, None)
                    st.session_state.documents_ready = bool(st.session_state.document_names)
                    st.session_state.processed_chunks = len(rag.documents)
                    st.rerun()
        if st.button("Remove all documents", use_container_width=True):
            rag.clear_documents()
            st.session_state.document_names = []
            st.session_state.document_bytes = {}
            st.session_state.documents_ready = False
            st.session_state.processed_chunks = 0
            st.rerun()

    st.divider()
    st.caption("Works with any text-based PDF. Answers use retrieved passages and page references; an OpenAI API key enables generated explanations.")

# Main content
st.markdown('<div class="dm-title">DocuMind AI</div>', unsafe_allow_html=True)
st.markdown('<div class="dm-subtitle">Explore your knowledge through intelligent conversations.</div>', unsafe_allow_html=True)
st.write("")

if st.session_state.documents_ready:
    metric1, metric2 = st.columns(2)
    metric1.metric("Documents", len(st.session_state.document_names))
    metric2.metric("Indexed chunks", st.session_state.processed_chunks)

messages = chat["messages"]

if not messages:
    st.markdown("### What would you like to understand today?")
    st.write("Ask questions, create study notes, summarize PDFs, or explore key ideas.")
    c1, c2, c3 = st.columns(3)
    with c1:
        ask_docs = st.button("📚  Ask your documents\n\nFind answers from your PDFs", use_container_width=True)
    with c2:
        discover = st.button("🔎  Discover information\n\nFind important details", use_container_width=True)
    with c3:
        study = st.button("📝  Create study notes\n\nUnderstand the main ideas", use_container_width=True)
    starter = None
    if ask_docs:
        starter = "What are the main topics covered in my uploaded documents?"
    elif discover:
        starter = "Find the most important information and facts in my uploaded documents."
    elif study:
        starter = "Create concise study notes from my uploaded documents."
else:
    starter = None

for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))

if messages and messages[-1]["role"] == "assistant":
    with st.expander("Answer actions", expanded=False):
        action1, action2 = st.columns(2)
        with action1:
            st.code(messages[-1]["content"], language=None)
        with action2:
            if st.button("Regenerate last answer", use_container_width=True):
                previous_user = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "user"), None)
                if previous_user:
                    chat["messages"].pop()  # remove assistant response
                    if chat["messages"] and chat["messages"][-1]["role"] == "user":
                        chat["messages"].pop()  # re-add the same prompt through normal flow
                    st.session_state["regenerate_question"] = previous_user
                    st.rerun()

question = starter or st.session_state.pop("regenerate_question", None) or st.chat_input("Message DocuMind AI...")

if question:
    chat = active_chat()
    prior_messages = chat["messages"][-8:]
    chat["messages"].append({"role": "user", "content": question})
    if chat["title"] == "New chat":
        chat["title"] = question[:32] + ("..." if len(question) > 32 else "")

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if is_small_talk(question):
            response = small_talk_response(question)
            sources = []
            st.markdown(response)
        elif is_general_chat(question):
            response = rag.generate_general_response(question, prior_messages)
            sources = []
            st.markdown(response)
        elif not st.session_state.documents_ready:
            response = "Please upload and process your PDF documents before asking document-based questions. I can still help with greetings and general chat."
            sources = []
            st.info(response)
        else:
            with st.spinner("Understanding your question and searching your documents..."):
                context_query = rag.build_contextual_query(question, prior_messages)
                results = rag.search(question, top_k=7, threshold=0.12)
                response, sources = rag.generate_answer(
                    question=question,
                    results=results,
                    history=prior_messages,
                )
            st.markdown(response)
            show_sources(sources)

    chat["messages"].append({"role": "assistant", "content": response, "sources": sources})
    st.session_state.last_question = question
    st.session_state.last_response = response
    st.session_state.last_sources = sources
    st.rerun()
