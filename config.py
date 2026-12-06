
import os
from pathlib import Path
from dotenv import load_dotenv


# Project root directory
BASE_DIR = Path(__file__).resolve().parent


# Load .env from project root  # Before Docker
#load_dotenv(BASE_DIR / ".env")

#After Docker
load_dotenv(BASE_DIR / ".env", override=False)

# Ollama configuration
OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
).rstrip("/")

OLLAMA_GENERATE_URL = (
    f"{OLLAMA_BASE_URL}/api/generate"
)


# FastAPI configuration
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# ChromaDB configuration
CHROMA_PATH = str(
    BASE_DIR / os.getenv(
        "CHROMA_PATH",
        "chroma_db"
    )
)

CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "rag_documents"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "all-MiniLM-L6-v2"
)


# Retrieval configuration
CANDIDATE_K = int(
    os.getenv("CANDIDATE_K", "20")
)

FINAL_K = int(
    os.getenv("FINAL_K", "5")
)


# Timeout configuration
OLLAMA_TIMEOUT = int(
    os.getenv("OLLAMA_TIMEOUT", "300")
)

API_TIMEOUT = int(
    os.getenv("API_TIMEOUT", "300")
)
