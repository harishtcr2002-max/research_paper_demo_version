import os
from pathlib import Path
from dotenv import load_dotenv
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
def env_int(name, default, minimum=1):
    value=int(os.getenv(name,str(default)))
    if value < minimum: raise ValueError(f"{name} must be >= {minimum}")
    return value
DATA_DIR=Path(os.getenv("DATA_DIR",str(ROOT_DIR/"data"))).expanduser().resolve()
UPLOAD_DIR=DATA_DIR/"uploads"; EXTRACTED_DIR=DATA_DIR/"extracted"; EXPORT_DIR=DATA_DIR/"exports"
LOG_DIR=Path(os.getenv("LOG_DIR",str(ROOT_DIR/"logs"))).expanduser().resolve()
DB_PATH=Path(os.getenv("DB_PATH",str(DATA_DIR/"papers.db"))).expanduser().resolve()
QDRANT_PATH=Path(os.getenv("QDRANT_PATH",str(DATA_DIR/"qdrant"))).expanduser().resolve()
for p in (DATA_DIR,UPLOAD_DIR,EXTRACTED_DIR,EXPORT_DIR,LOG_DIR,DB_PATH.parent,QDRANT_PATH.parent): p.mkdir(parents=True,exist_ok=True)
LLM_PROVIDER=os.getenv("LLM_PROVIDER","ollama").strip().lower()
OLLAMA_BASE_URL=os.getenv("OLLAMA_BASE_URL", "").rstrip("/")
OLLAMA_MODEL=os.getenv("OLLAMA_MODEL","tinyllama").strip()
OPENAI_BASE_URL=os.getenv("OPENAI_BASE_URL", "").rstrip("/")
OPENAI_API_KEY=os.getenv("OPENAI_API_KEY","")
OPENAI_MODEL=os.getenv("OPENAI_MODEL","llama-3.3-70b-versatile").strip()
LLM_TEMPERATURE=float(os.getenv("LLM_TEMPERATURE","0.2")); LLM_TIMEOUT=env_int("LLM_TIMEOUT",180)
EMBEDDING_PROVIDER=os.getenv("EMBEDDING_PROVIDER","ollama").strip().lower()
if EMBEDDING_PROVIDER != "ollama":
    raise ValueError("This V5 build is configured for Ollama embeddings. Set EMBEDDING_PROVIDER=ollama.")
EMBEDDING_MODEL=os.getenv("EMBEDDING_MODEL","nomic-embed-text").strip()
EMBEDDING_DIMENSIONS=env_int("EMBEDDING_DIMENSIONS",768)
QDRANT_COLLECTION=os.getenv("QDRANT_COLLECTION","research_papers_nomic_embed_text_768")
CHUNK_SIZE=env_int("CHUNK_SIZE",7000); CHUNK_OVERLAP=int(os.getenv("CHUNK_OVERLAP","700"))
if CHUNK_OVERLAP<0 or CHUNK_OVERLAP>=CHUNK_SIZE: raise ValueError("CHUNK_OVERLAP must be >=0 and smaller than CHUNK_SIZE")
MAX_CHUNKS=int(os.getenv("MAX_CHUNKS","30")); SYNTHESIS_GROUP_SIZE=env_int("SYNTHESIS_GROUP_SIZE",5,2)
OCR_ENABLED=os.getenv("OCR_ENABLED","false").lower() in {"1","true","yes","on"}
OCR_LANGUAGES=[x.strip() for x in os.getenv("OCR_LANGUAGES","en").split(",") if x.strip()]
OCR_MIN_PAGE_CHARS=env_int("OCR_MIN_PAGE_CHARS",40); OCR_DPI=env_int("OCR_DPI",220)
MAX_UPLOAD_MB=env_int("MAX_UPLOAD_MB",100); API_BASE_URL=os.getenv("API_BASE_URL", "").rstrip("/")
VECTOR_TOP_K=env_int("VECTOR_TOP_K",15); KEYWORD_TOP_K=env_int("KEYWORD_TOP_K",15); FINAL_TOP_K=env_int("FINAL_TOP_K",8)
EMBEDDING_SEGMENT_CHARS=env_int("EMBEDDING_SEGMENT_CHARS",1200)
EMBEDDING_SEGMENT_OVERLAP=int(os.getenv("EMBEDDING_SEGMENT_OVERLAP","120"))
