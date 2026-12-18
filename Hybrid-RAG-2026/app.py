import logging
import tempfile
import time
from pathlib import Path

import streamlit as st

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_PDF_PATH, TOP_K_FINAL
from src.ingestion import build_and_save_indexes
from src.pipeline import answer_question
from src.retrieval import indexes_exist
from src.security import validate_pdf_bytes

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Invest Telangana 2026 — Hybrid RAG",
    page_icon="📊",
    layout="wide",
)

st.title("Invest Telangana Global Summit 2026 — Hybrid RAG")
st.caption(
    "Grounded Q&A using FAISS semantic search + BM25 keyword retrieval + Gemini "
    "(with SHA-256 index verification, similarity thresholding & prompt-injection defenses)"
)

with st.sidebar:
    st.header("1. Data Ingestion")
    uploaded_pdf = st.file_uploader("Upload PDF Report (optional)", type=["pdf"])
    chunk_size = st.number_input(
        "Chunk Size", min_value=200, max_value=2000, value=CHUNK_SIZE, step=100
    )
    chunk_overlap = st.number_input(
        "Chunk Overlap", min_value=0, max_value=500, value=CHUNK_OVERLAP, step=50
    )

    if st.button("Build / Rebuild Indexes", type="primary", use_container_width=True):
        tmp_path: Path | None = None
        try:
            with st.spinner("Validating PDF, chunking, embedding, and building indexes..."):
                if uploaded_pdf is not None:
                    raw_bytes = uploaded_pdf.read()
                    validate_pdf_bytes(raw_bytes, uploaded_pdf.name)
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(raw_bytes)
                        tmp_path = Path(tmp.name)
                    target_pdf = tmp_path
                    source_name = uploaded_pdf.name
                else:
                    target_pdf = DEFAULT_PDF_PATH
                    source_name = DEFAULT_PDF_PATH.name

                stats = build_and_save_indexes(
                    pdf_path=target_pdf,
                    chunk_size=int(chunk_size),
                    chunk_overlap=int(chunk_overlap),
                    source_name=source_name,
                )
            st.success(
                f"Indexed {stats['pages']} pages into {stats['chunks']} chunks "
                f"({stats['source_file']}). SHA-256 manifest saved."
            )
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected ingestion error")
            st.error("Ingestion failed due to an unexpected error. Check logs for details.")
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    st.divider()
    st.header("2. Retrieval Settings")
    dense_weight = st.slider("Semantic (FAISS) Weight", 0.0, 1.0, 0.7, 0.1)
    bm25_weight = round(1.0 - dense_weight, 1)
    st.caption(f"Keyword (BM25) Weight: **{bm25_weight}**")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=TOP_K_FINAL)

if not indexes_exist():
    st.info(
        "No verified index found yet. Place `Invest Telangana Global Summit 2026 Report.pdf` in `data/` "
        "(or upload it in the sidebar) and click **Build / Rebuild Indexes**."
    )

st.subheader("Ask a Question")
sample_questions = [
    "What is the total investment commitment and how does it compare to 2025?",
    "Explain the CURE, PURE, and RARE three-zone growth framework.",
    "Which sector attracted the highest investment commitments?",
    "What global partnerships and education announcements were made?",
]
cols = st.columns(2)
for idx, sq in enumerate(sample_questions):
    if cols[idx % 2].button(sq, use_container_width=True):
        st.session_state["question_input"] = sq

question = st.text_input(
    "Enter your question:",
    value=st.session_state.get("question_input", ""),
    placeholder="e.g., How many projects held immediate groundbreaking within 48 hours?",
)

if st.button("Get Grounded Answer", type="primary"):
    last_ts = st.session_state.get("last_query_ts", 0.0)
    if time.time() - last_ts < 2.0:
        st.warning("Please wait 2 seconds between queries.")
    elif not question.strip():
        st.warning("Please enter a question first.")
    elif not indexes_exist():
        st.error("Please build the indexes from the sidebar before querying.")
    else:
        st.session_state["last_query_ts"] = time.time()
        try:
            with st.spinner("Retrieving hybrid context and generating answer..."):
                result = answer_question(
                    question=question,
                    dense_weight=dense_weight,
                    bm25_weight=bm25_weight,
                    top_k=top_k,
                )

            st.markdown("### Answer")
            st.write(result["answer"])

            is_refusal = "do not contain this information" in result["answer"].lower()
            if not is_refusal and result["sources"]:
                st.markdown("### Supporting Chunks & Citations")
                for doc in result["sources"]:
                    page = doc.metadata.get("page_number", "?")
                    chunk_id = doc.metadata.get("chunk_id", "unknown")
                    matched_by = doc.metadata.get("matched_by", "N/A")
                    rrf_score = doc.metadata.get("rrf_score", 0.0)
                    distance = doc.metadata.get("faiss_distance", "N/A")

                    with st.expander(
                        f"Page {page} • {chunk_id} • Matched by: {matched_by} "
                        f"• RRF: {rrf_score} • Dist: {distance}"
                    ):
                        st.write(doc.page_content)
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            st.error(str(exc))
        except Exception:
            logger.exception("Unexpected query error")
            st.error("Query failed due to an unexpected error. Check logs for details.")
