"""Ollama embedding adapter; no SentenceTransformer download is required."""
import requests
from backend.config import EMBEDDING_MODEL, EMBEDDING_DIMENSIONS, OLLAMA_BASE_URL

class EmbeddingService:
    def embed_documents(self, texts):
        if not texts:
            return []
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": EMBEDDING_MODEL, "input": texts},
            timeout=600,
        )
        if response.status_code == 404:
            raise RuntimeError(
                "Ollama /api/embed endpoint is unavailable. Update Ollama and run "
                f"`ollama pull {EMBEDDING_MODEL}`."
            )
        response.raise_for_status()
        vectors = response.json().get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise RuntimeError("Ollama returned an unexpected embeddings response.")
        actual = len(vectors[0])
        if actual != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f".env configures {EMBEDDING_DIMENSIONS} dimensions, but "
                f"{EMBEDDING_MODEL} returned {actual}. Correct EMBEDDING_DIMENSIONS "
                "and use a new QDRANT_COLLECTION before reindexing."
            )
        if any(len(vector) != actual for vector in vectors):
            raise ValueError("Ollama returned vectors with inconsistent dimensions.")
        return vectors

    def embed_query(self, text):
        return self.embed_documents([text])[0]

service = EmbeddingService()
