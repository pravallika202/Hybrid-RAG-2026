# Invest Telangana Global Summit 2026 — Hybrid RAG

End-to-end Retrieval-Augmented Generation (RAG) app combining **FAISS semantic vector search**, **BM25 lexical keyword search**, and **Weighted Reciprocal Rank Fusion (RRF)** with **Gemini** embeddings and generation.

## Architecture
1. **Ingestion (`src/ingestion.py`)**: Loads PDF with 1-indexed page metadata, applies fixed-size chunking with overlap, embeds chunks using `models/gemini-embedding-001`, saves a FAISS index + JSON BM25 store, and writes a SHA-256 integrity manifest.
2. **Retrieval (`src/retrieval.py`)**: Verifies SHA-256 checksums, runs FAISS + BM25 in parallel, and merges results with Weighted RRF.
3. **Pipeline (`src/pipeline.py`)**: Isolates retrieved text inside `<context>` delimiters, enforces inline `[Page X, chunk_Y]` citations, and generates grounded answers via LCEL.
4. **UI (`app.py`)**: Streamlit interface for ingestion, weight tuning, rate-limited querying, and expandable chunk verification.

## Security Controls (OWASP LLM Top 10 Alignment)
| Risk | Control |
| :--- | :--- |
| Prompt Injection | Regex query filter + `<context>` XML isolation + delimiter neutralization |
| Secrets Management | `GOOGLE_API_KEY` loaded strictly from `.env`; `.gitignore` excludes `.env` and `storage/` |
| Resource Abuse | 15 MB PDF cap, PDF magic-byte check, 500-char query limit, `max_output_tokens=1024`, 2s rate limit |
| Grounding / Hallucination | `temperature=0.1`, strict context-only prompt, inline page/chunk citations |
| Storage Integrity | JSON storage for BM25 (no `pickle`) + SHA-256 manifest verified before loading FAISS |

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your GOOGLE_API_KEY to .env

streamlit run app.py

## AUTHOR

B.Pravallika (https://github.com/pravallika202/Hybrid-RAG-2026)


