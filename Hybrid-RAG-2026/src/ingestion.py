import json
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter

from src.config import (
    BM25_JSON_FILE,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FAISS_DIR,
    GEMINI_EMBEDDING_MODEL,
    MANIFEST_FILE,
    STORAGE_DIR,
    get_google_api_key,
)
from src.security import save_integrity_manifest


def load_pdf_with_metadata(pdf_path: Path, source_name: str | None = None) -> List[Document]:
    """Load PDF pages with normalized 1-indexed page metadata."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    if not docs:
        raise ValueError(f"No readable pages found in PDF: {pdf_path.name}")

    display_name = source_name or pdf_path.name
    for doc in docs:
        raw_page = doc.metadata.get("page", 0)
        doc.metadata["page_number"] = int(raw_page) + 1
        doc.metadata["source_file"] = display_name

    return docs


from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    docs: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """Apply recursive chunking with overlap while preserving sentence/paragraph boundaries."""
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )
    chunks = splitter.split_documents(docs)

    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"chunk_{idx + 1}"

    return chunks



def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Instantiate Gemini embeddings client using environment API key."""
    return GoogleGenerativeAIEmbeddings(
        model=GEMINI_EMBEDDING_MODEL,
        google_api_key=get_google_api_key(),
    )


def build_and_save_indexes(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    source_name: str | None = None,
) -> dict:
    """Parse PDF, chunk text, build FAISS index, save JSON chunks, and record SHA-256 manifest."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)

    raw_docs = load_pdf_with_metadata(pdf_path, source_name=source_name)
    chunks = chunk_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    if not chunks:
        raise ValueError("Chunking produced zero chunks. Check the PDF content.")

    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(FAISS_DIR))

    # Save BM25 chunks as plain JSON (avoids pickle deserialization risks)
    serializable_chunks = [
        {"page_content": c.page_content, "metadata": c.metadata} for c in chunks
    ]
    BM25_JSON_FILE.write_text(
        json.dumps(serializable_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_integrity_manifest(
        MANIFEST_FILE,
        [FAISS_DIR / "index.faiss", FAISS_DIR / "index.pkl", BM25_JSON_FILE],
    )

    return {
        "pages": len(raw_docs),
        "chunks": len(chunks),
        "source_file": source_name or pdf_path.name,
    }
