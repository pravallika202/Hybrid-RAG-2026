import json
from typing import Dict, List, Tuple

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from src.config import (
    BM25_JSON_FILE,
    FAISS_DIR,
    FAISS_MAX_DISTANCE,
    MANIFEST_FILE,
    STORAGE_DIR,
    TOP_K_BM25,
    TOP_K_DENSE,
    TOP_K_FINAL,
)
from src.ingestion import get_embeddings
from src.security import verify_integrity_manifest


def indexes_exist() -> bool:
    """Check whether FAISS, BM25 JSON, and integrity manifest exist on disk."""
    return (
        FAISS_DIR.exists()
        and (FAISS_DIR / "index.faiss").exists()
        and BM25_JSON_FILE.exists()
        and MANIFEST_FILE.exists()
    )


def load_retrievers(
    k_dense: int = TOP_K_DENSE,
    k_bm25: int = TOP_K_BM25,
) -> Tuple[FAISS, BM25Retriever]:
    """Verify artifact integrity, then load FAISS vector store and BM25 retriever."""
    if not indexes_exist():
        raise FileNotFoundError(
            "Indexes not found. Run ingestion first to build FAISS and BM25 indexes."
        )

    verify_integrity_manifest(MANIFEST_FILE, STORAGE_DIR)

    embeddings = get_embeddings()
    vector_store = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True,  # Verified against SHA-256 manifest above
    )

    raw_chunks = json.loads(BM25_JSON_FILE.read_text(encoding="utf-8"))
    chunks = [
        Document(page_content=c["page_content"], metadata=c["metadata"])
        for c in raw_chunks
    ]

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = k_bm25

    return vector_store, bm25_retriever




def hybrid_retrieve(
    query: str,
    vector_store: FAISS,
    bm25_retriever: BM25Retriever,
    dense_weight: float = 0.7,
    bm25_weight: float = 0.3,
    top_k: int = TOP_K_FINAL,
    k_dense: int = TOP_K_DENSE,
    max_distance: float = FAISS_MAX_DISTANCE,
    rrf_k: int = 60,
) -> List[Document]:
    """Combine threshold-filtered FAISS and BM25 results using Weighted RRF."""
    dense_with_scores = vector_store.similarity_search_with_score(query, k=k_dense)
    dense_docs = []
    for doc, distance in dense_with_scores:
        if distance <= max_distance:
            doc.metadata["faiss_distance"] = round(float(distance), 4)
            dense_docs.append(doc)

    # If semantic search finds zero relevant chunks, return empty to trigger refusal
    if not dense_docs:
        return []

    bm25_docs = bm25_retriever.invoke(query)

    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    sources_map: Dict[str, List[str]] = {}

    def _add_results(docs: List[Document], weight: float, label: str) -> None:
        for rank, doc in enumerate(docs, start=1):
            key = doc.metadata.get("chunk_id") or doc.page_content[:120]
            scores[key] = scores.get(key, 0.0) + weight * (1.0 / (rrf_k + rank))
            doc_map[key] = doc
            sources_map.setdefault(key, [])
            if label not in sources_map[key]:
                sources_map[key].append(label)

    _add_results(dense_docs, dense_weight, "Semantic (FAISS)")
    _add_results(bm25_docs, bm25_weight, "Keyword (BM25)")

    ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)[:top_k]

    fused_docs: List[Document] = []
    for key in ranked_keys:
        doc = doc_map[key]
        doc.metadata["rrf_score"] = round(scores[key], 4)
        doc.metadata["matched_by"] = ", ".join(sources_map[key])
        fused_docs.append(doc)

    return fused_docs
