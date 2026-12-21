
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class RAGEngine:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.documents = []
        self.embeddings = None

    def add_documents(self, chunks):
        if not chunks:
            return

        self.documents.extend(chunks)
        texts = [doc["text"] for doc in self.documents]

        self.embeddings = self.model.encode(
            texts,
            convert_to_numpy=True
        )

    def search(self, question, top_k=3, threshold=0.25):
        if not self.documents or self.embeddings is None:
            return []

        question_embedding = self.model.encode(
            [question],
            convert_to_numpy=True
        )

        similarities = cosine_similarity(
            question_embedding,
            self.embeddings
        )[0]

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in top_indices:
            score = float(similarities[index])

            if score >= threshold:
                result = self.documents[index].copy()
                result["score"] = round(score, 4)
                results.append(result)

        return results
