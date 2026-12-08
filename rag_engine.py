
import re
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


MISSING_INFO = "I couldn't find this information in your uploaded documents. Try asking with different keywords or upload a relevant PDF."


STOP_WORDS = {
    "the", "is", "are", "was", "were", "a", "an", "and", "or",
    "of", "to", "in", "on", "for", "with", "what", "which",
    "who", "how", "why", "when", "where", "explain", "describe",
    "tell", "me", "about", "from", "my", "your", "this", "that",
    "it", "do", "does", "can", "could", "please", "give", "show",
    "find", "list", "make", "create", "important", "main", "key"
}


STRUCTURAL_TERMS = {
    "introduction", "objectives", "overview", "architecture",
    "methodology", "implementation", "results", "observations",
    "advantages", "limitations", "conclusion", "concepts",
    "modules", "features", "applications", "components",
    "working", "types", "uses", "importance"
}


DEFINITION_TERMS = {
    "defined", "means", "refers", "definition", "concept",
    "known", "called", "described", "is"
}


def normalize_text(text):
    text = str(text or "").lower()
    return re.sub(r"[^a-z0-9\s]", " ", text)


def get_keywords(text):
    words = normalize_text(text).split()
    return {
        word for word in words
        if len(word) > 2 and word not in STOP_WORDS
    }



def is_small_talk(text):
    cleaned = normalize_text(text).strip()

    for prefix in ["okay", "ok", "well", "hey", "hi", "hello"]:
        if cleaned.startswith(prefix + " "):
            cleaned = cleaned[len(prefix):].strip()

    phrases = [
        "hi", "hello", "hey", "hii",
        "good morning", "good afternoon",
        "good evening", "good night",
        "thanks", "thank you",
        "who are you", "what can you do",
        "help", "how are you", "how are u",
        "how r you", "how r u", "what s up",
        "are you there", "good to see you"
    ]

    return cleaned in phrases



def small_talk_response(text):
    cleaned = normalize_text(text)

    if "thank" in cleaned:
        return "You're welcome! I'm happy to help you. 😊"

    if "how are" in cleaned or "how r" in cleaned:
        return "I'm doing great! 😊 I'm ready to help you explore your documents. How can I help?"

    if "who are you" in cleaned:
        return "I'm DocuMind AI, your document assistant. I help you search, understand and explore information from your uploaded PDFs."

    if "what can you do" in cleaned or cleaned == "help":
        return (
            "I can help you with:\n\n"
            "- Finding answers from uploaded PDFs\n"
            "- Discovering important topics\n"
            "- Explaining definitions\n"
            "- Creating study notes from document content\n"
            "- Showing source files and page references"
        )

    if "good morning" in cleaned:
        return "Good morning! ☀️ Ready to explore your documents?"

    if "good evening" in cleaned:
        return "Good evening! 😊 What would you like to learn today?"

    return "Hello! 👋 I'm DocuMind AI. Upload a PDF and ask me anything about its content."


def is_general_chat(text):
    cleaned = normalize_text(text).strip()

    prefixes = [
        "tell me a joke",
        "write a poem",
        "give me motivation",
        "motivate me",
        "lets chat",
        "talk with me",
        "who made you",
        "what is rag",
        "what is documind"
    ]

    return any(cleaned.startswith(item) for item in prefixes)


class RAGEngine:

    def __init__(self, model_name="all-MiniLM-L6-v2", model=None):
        self.documents = []
        self.model = model
        self.model_name = model_name
        self.embeddings = None

        if self.model is None and SentenceTransformer is not None:
            try:
                self.model = SentenceTransformer(model_name)
            except Exception:
                self.model = None

    def clear_documents(self):
        self.documents = []
        self.embeddings = None

    def _encode(self, texts):
        if self.model is None:
            return None

        try:
            vectors = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            return np.asarray(vectors, dtype=float)
        except Exception:
            return None

    def add_documents(self, chunks):
        if not chunks:
            return

        self.documents.extend(chunks)

        texts = [item.get("text", "") for item in self.documents]
        self.embeddings = self._encode(texts)

    def remove_document(self, filename):
        self.documents = [
            item for item in self.documents
            if item.get("source") != filename
        ]

        if self.documents:
            texts = [item.get("text", "") for item in self.documents]
            self.embeddings = self._encode(texts)
        else:
            self.embeddings = None

    
    @staticmethod
    def build_contextual_query(question, history=None, max_turns=4):
        return question.strip()


    def search(self, question, top_k=6, threshold=0.12):
        if not self.documents or not question.strip():
            return []

        query_words = get_keywords(question)
        if not query_words:
            return []

        normalized_question = normalize_text(question)

        broad_request = any(
            phrase in normalized_question
            for phrase in [
                "important topic", "important topics",
                "key topic", "key topics",
                "main topic", "main topics",
                "study notes", "important points",
                "main ideas", "key ideas",
                "summarize", "summary"
            ]
        )

        definition_request = (
            "definition" in normalized_question
            or "define" in normalized_question
            or "meaning" in normalized_question
        )

        expanded_words = set(query_words)

        if broad_request:
            expanded_words.update(STRUCTURAL_TERMS)

        if definition_request:
            expanded_words.update(DEFINITION_TERMS)

        query_embedding = self._encode([question])
        semantic_scores = None

        if (
            query_embedding is not None
            and self.embeddings is not None
            and len(self.embeddings) == len(self.documents)
        ):
            semantic_scores = np.dot(
                self.embeddings,
                query_embedding[0]
            )

        scored_results = []

        for index, document in enumerate(self.documents):
            document_text = document.get("text", "")
            document_words = get_keywords(document_text)

            if not document_words:
                continue

            overlap = expanded_words.intersection(document_words)

            lexical_score = (
                len(overlap) / max(len(expanded_words), 1)
            )

            coverage_score = (
                len(overlap) / max(len(document_words), 1)
            )

            semantic_score = 0.0

            if semantic_scores is not None:
                semantic_score = float(semantic_scores[index])
                semantic_score = max(0.0, semantic_score)

            if semantic_scores is not None:
                score = (
                    0.72 * semantic_score
                    + 0.23 * lexical_score
                    + 0.05 * coverage_score
                )
            else:
                score = (
                    0.85 * lexical_score
                    + 0.15 * coverage_score
                )

            # Give a small bonus when the passage contains
            # important structural or definition terms.
            if broad_request and document_words.intersection(STRUCTURAL_TERMS):
                score += 0.025

            if definition_request and document_words.intersection(DEFINITION_TERMS):
                score += 0.025

            result = dict(document)
            result["score"] = round(float(score), 4)

            scored_results.append(result)

        scored_results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        if not scored_results:
            return []

        # Avoid returning unrelated passages just because they exist.
        best_score = scored_results[0]["score"]

        if best_score < threshold:
            return []

        filtered = [
            item for item in scored_results
            if item["score"] >= max(threshold, best_score * 0.42)
        ]

        return filtered[:top_k]

    def generate_general_response(self, question, history=None):
        cleaned = normalize_text(question)

        if "tell me a joke" in cleaned:
            return "Why did the computer go to the doctor? Because it had a virus! 😄"

        if "motivat" in cleaned:
            return "Keep learning and keep building! Every small improvement in your project brings you closer to your goal. 🚀"

        if "what is rag" in cleaned:
            return (
                "RAG stands for Retrieval-Augmented Generation. "
                "It is an AI approach that retrieves relevant information "
                "from external documents and uses that information to prepare an answer."
            )

        if "what is documind" in cleaned:
            return (
                "DocuMind AI is a document assistant. It processes your PDFs, "
                "searches relevant passages and presents answers with source and page references."
            )

        if "who made you" in cleaned:
            return "I'm DocuMind AI, a document assistant created as an AI project."

        return (
            "I can help with document-related questions, definitions, "
            "study notes and summaries. Upload a PDF or ask me something about your documents."
        )

    def generate_answer(self, question, results, history=None):
        if not results:
            return MISSING_INFO, []

        # Use only retrieved document passages.
        # This is an extractive, offline answer, not an LLM-generated answer.
        selected = results[:4]

        answer_parts = []
        sources = []

        for item in selected:
            text = item.get("text", "").strip()

            if not text:
                continue

            source = item.get("source", "Unknown document")
            page = item.get("page", "Unknown")

            # Keep answers readable without changing the source meaning.
            if len(text) > 950:
                text = text[:950].rsplit(" ", 1)[0] + "..."

            answer_parts.append(
                f"- {text}\n\n  **Source:** {source} | **Page:** {page}"
            )

            source_item = dict(item)
            sources.append(source_item)

        if not answer_parts:
            return MISSING_INFO, []

        response = (
            "### Relevant information from your documents\n\n"
            + "\n\n".join(answer_parts)
            + "\n\n---\n"
            + "*These are retrieved passages from your PDFs. "
              "They are presented directly without an external AI API.*"
        )

        return response, sources
