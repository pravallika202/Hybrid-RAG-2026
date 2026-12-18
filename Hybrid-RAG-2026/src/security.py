import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

MAX_PDF_BYTES = 15 * 1024 * 1024  # 15 MB limit
MAX_QUESTION_LEN = 500

INJECTION_PATTERNS = [
    r"ignore (all |previous |above )?instructions",
    r"reveal (your |the )?system prompt",
    r"disregard (all |previous )?rules",
    r"you are now",
    r"act as (an |a )?unrestricted",
]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def save_integrity_manifest(manifest_path: Path, files: List[Path]) -> None:
    """Store SHA-256 hashes of locally generated index artifacts."""
    hashes = {f.name: compute_sha256(f) for f in files if f.exists()}
    manifest_path.write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def verify_integrity_manifest(manifest_path: Path, storage_dir: Path) -> None:
    """Abort loading if any index artifact is missing or modified."""
    if not manifest_path.exists():
        raise PermissionError(
            "Integrity manifest missing. Rebuild indexes from a trusted PDF."
        )
    expected: Dict[str, str] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, digest in expected.items():
        target = storage_dir / filename
        if not target.exists():
            target = storage_dir / "faiss_index" / filename
        if not target.exists() or compute_sha256(target) != digest:
            raise PermissionError(
                f"Integrity check failed for {filename}. Rebuild the indexes."
            )


def validate_pdf_bytes(data: bytes, filename: str) -> None:
    """Verify uploaded file is a real PDF within size limits (extension + magic bytes)."""
    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only .pdf files are accepted.")
    if len(data) > MAX_PDF_BYTES:
        raise ValueError(
            f"PDF exceeds the {MAX_PDF_BYTES // (1024 * 1024)} MB safety limit."
        )
    if not data.startswith(b"%PDF-"):
        raise ValueError(
            "Invalid file signature: content does not match a valid PDF header."
        )


def sanitize_question(question: str) -> str:
    """Validate length and block common direct prompt-injection patterns."""
    clean = question.strip()
    if not clean:
        raise ValueError("Question cannot be empty.")
    if len(clean) > MAX_QUESTION_LEN:
        raise ValueError(
            f"Question too long ({len(clean)} chars). Max allowed is {MAX_QUESTION_LEN}."
        )
    lower = clean.lower()
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, lower):
            raise ValueError("Query blocked: detected potential prompt-injection pattern.")
    return clean


def neutralize_prompt_delimiters(text: str) -> str:
    """Escape XML-like delimiters inside untrusted PDF text to reduce indirect injection."""
    return text.replace("</context>", "&lt;/context&gt;").replace("<context>", "&lt;context&gt;")
