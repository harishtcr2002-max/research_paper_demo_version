"""Run after `ollama pull nomic-embed-text` and with Ollama running."""
from backend.vectorstore.embeddings import service
from backend.config import EMBEDDING_MODEL, EMBEDDING_DIMENSIONS

vectors = service.embed_documents([
    "Transformer attention mechanisms allow models to focus on relevant tokens.",
    "A research paper describes its methodology and experimental results.",
])
assert len(vectors) == 2
assert all(len(vector) == EMBEDDING_DIMENSIONS for vector in vectors)
print(f"OK: {EMBEDDING_MODEL} returned {len(vectors)} vectors of {EMBEDDING_DIMENSIONS} dimensions.")
