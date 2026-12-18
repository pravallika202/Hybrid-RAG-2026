import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STORAGE_DIR = BASE_DIR / "storage"
FAISS_DIR = STORAGE_DIR / "faiss_index"
BM25_JSON_FILE = STORAGE_DIR / "bm25_chunks.json"
MANIFEST_FILE = STORAGE_DIR / "integrity_manifest.json"

DEFAULT_PDF_PATH = DATA_DIR / "Invest Telangana Global Summit 2026 Report.pdf"

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

TOP_K_DENSE = int(os.getenv("TOP_K_DENSE", "4"))
TOP_K_BM25 = int(os.getenv("TOP_K_BM25", "4"))
TOP_K_FINAL = int(os.getenv("TOP_K_FINAL", "5"))
FAISS_MAX_DISTANCE = float(os.getenv("FAISS_MAX_DISTANCE", "0.95"))


def get_google_api_key() -> str:
    """Fetch and validate the Google API key from environment variables."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is not set. Add it to your .env file or environment variables."
        )
    return api_key
