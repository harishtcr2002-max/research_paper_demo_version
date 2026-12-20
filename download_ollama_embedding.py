"""Download the configured Ollama embedding model, then verify its vector size."""
import shutil
import subprocess
import sys
from backend.config import EMBEDDING_MODEL

if not shutil.which("ollama"):
    raise SystemExit("Ollama CLI was not found. Install Ollama for Windows and reopen PowerShell.")
print(f"Downloading Ollama embedding model: {EMBEDDING_MODEL}")
result = subprocess.run(["ollama", "pull", EMBEDDING_MODEL], check=False)
if result.returncode:
    raise SystemExit(result.returncode)
print("Download completed. Testing the embedding endpoint...")
from backend.vectorstore.embeddings import service
from backend.config import EMBEDDING_DIMENSIONS
vector = service.embed_query("Research paper analysis and semantic search")
print("Model:", EMBEDDING_MODEL)
print("Embedding dimensions:", len(vector))
assert len(vector) == EMBEDDING_DIMENSIONS
print("Embedding test successful!")
