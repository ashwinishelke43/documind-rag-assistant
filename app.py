import streamlit as st

from document_processor import process_pdf
from rag_engine import RAGEngine
from guardrails import check_request
from token_tracker import estimate_tokens, record_usage

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide"
)


# Custom styling
st.markdown("""

<style>
.stApp {
    background: #ffffff;
    color: #111827;
}

[data-testid="stSidebar"] {
    background: #f8fafc;
    border-right: 1px solid #e5e7eb;
}

[data-testid="stSidebar"] * {
    color: #111827 !important;
}

.main-title {
    font-size: 34px;
    font-weight: 700;
    color: #111827;
}

.subtitle {
    color: #6b7280;
    font-size: 15px;
}

h1, h2, h3, h4, p, label, span {
    color: #111827;
}

.stChatMessage {
    background: #f8fafc;
    border-radius: 14px;
    border: 1px solid #eeeeee;
}

.stButton > button {
    background: #ffffff;
    color: #111827;
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 18px;
    min-height: 85px;
    text-align: left;
}

.stButton > button:hover {
    border-color: #9ca3af;
    background: #f9fafb;
    color: #111827;
}

.stChatInput textarea {
    color: #111827 !important;
    background: #ffffff !important;
}
</style>

""", unsafe_allow_html=True)


# Load the embedding model once
@st.cache_resource
def load_rag_engine():
    return RAGEngine()


rag = load_rag_engine()


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False

if "document_names" not in st.session_state:
    st.session_state.document_names = []


# Sidebar
with st.sidebar:

    st.title("🧠 DocuMind AI")

    st.caption("Your Knowledge. One Intelligent Workspace.")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.subheader("My Documents")

    uploaded_files = st.file_uploader(
        "Upload your PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_upload"
    )

    if st.button("Process Documents", use_container_width=True):

        if not uploaded_files:
            st.warning("Please upload at least one PDF.")

        else:
            all_chunks = []
            document_names = []

            with st.spinner("Reading and understanding documents..."):

                for pdf in uploaded_files:
                    pdf.seek(0)

                    chunks = process_pdf(pdf, pdf.name)

                    all_chunks.extend(chunks)
                    document_names.append(pdf.name)

                if all_chunks:
                    rag.documents = []
                    rag.embeddings = None
                    rag.add_documents(all_chunks)

                    st.session_state.documents_ready = True
                    st.session_state.document_names = document_names
                    st.session_state.messages = []

                    st.success(
                        f"Processed {len(all_chunks)} document chunks!"
                    )

                else:
                    st.error(
                        "No readable text found in these PDFs."
                    )

    if st.session_state.document_names:

        st.divider()
        st.caption("UPLOADED FILES")

        for name in st.session_state.document_names:
            st.write("📄 " + name)

    st.divider()

    st.caption("AI-powered document workspace")


# Main workspace
st.markdown(
    '<div class="main-title">DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Explore your knowledge through intelligent conversations.</div>',
    unsafe_allow_html=True
)

st.write("")


# Welcome screen

# Welcome screen
suggested_question = None

if not st.session_state.messages:

    st.markdown(
        "## What would you like to understand today?"
    )

    st.write(
        "Upload your documents and explore them with AI."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button(
            "📚 Ask your documents\n\nFind answers from your PDFs",
            use_container_width=True
        ):
            suggested_question = (
                "What are the main topics covered in my uploaded documents?"
            )

    with col2:
        if st.button(
            "🔍 Discover information\n\nFind important details",
            use_container_width=True
        ):
            suggested_question = (
                "Find the most important information and facts in my uploaded documents."
            )

    with col3:
        if st.button(
            "📝 Explore key points\n\nUnderstand the main ideas",
            use_container_width=True
        ):
            suggested_question = (
                "Explain the key points and main ideas from my uploaded documents."
            )



# Display conversation history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            for source in message["sources"]:

                with st.expander(
                    f"📄 {source['source']} | Page {source['page']}"
                ):

                    st.write(source["text"])

                    st.caption(
                        f"Similarity score: {source['score']}"
                    )



# Chat input
chat_question = st.chat_input(
    "Message DocuMind AI..."
)

question = suggested_question or chat_question

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        # 1. Check safety and scope before retrieval
        guardrail_result = check_request(question)

        if not guardrail_result["allowed"]:

            response = guardrail_result["message"]
            sources = []

            st.warning(response)

        # 2. Check whether documents are uploaded
        elif not st.session_state.documents_ready:

            response = (
                "Please upload and process your PDF documents "
                "before asking document-based questions."
            )

            sources = []
            st.info(response)

        else:

            # 3. Retrieve relevant document passages
            with st.spinner("Searching your documents..."):

                results = rag.search(
                    question,
                    top_k=4,
                    threshold=0.15
                )

            if results:

                response = (
                    "I found relevant information in your uploaded "
                    "documents. Here are the passages supporting "
                    "your question. Please verify the sources below."
                )

                sources = results

                st.markdown(response)

                for source in sources:

                    with st.expander(
                        f"📄 {source['source']} | Page {source['page']}"
                    ):

                        st.write(source["text"])

                        st.caption(
                            f"Similarity score: {source['score']}"
                        )

                st.caption(
                    "These are retrieved passages, not AI-generated "
                    "answers. No unsupported answer has been generated."
                )

                # 4. Measure local retrieval token estimates
                input_text = question + "\n" + "\n".join(
                    source["text"] for source in sources
                )

                output_text = response

                usage = record_usage(
                    input_tokens=estimate_tokens(input_text),
                    output_tokens=estimate_tokens(output_text),
                    model="local-rag-estimate"
                )

                st.caption(
                    f"Estimated processing tokens: "
                    f"{usage['total_tokens']} "
                    "(local estimate, not API billing tokens)"
                )

            else:

                response = (
                    "I couldn't find sufficiently relevant information "
                    "in your uploaded documents. Please try rephrasing "
                    "your question or upload a more relevant document."
                )

                sources = []
                st.info(response)

    # 5. Save conversation
    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "sources": sources
    })
