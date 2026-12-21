"""PDF extraction and page-aware chunking."""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO, Any

from pypdf import PdfReader


def extract_text_from_pdf(pdf_file: bytes | BinaryIO) -> list[dict[str, Any]]:
    """Extract readable text page by page, preserving original page numbers."""
    source = BytesIO(pdf_file) if isinstance(pdf_file, (bytes, bytearray)) else pdf_file
    reader = PdfReader(source)

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password-protected and could not be opened.") from exc

    pages: list[dict[str, Any]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append({"text": page_text, "page": page_number})
    return pages


def split_into_chunks(
    text: str,
    chunk_size: int = 450,
    overlap: int = 70,
) -> list[str]:
    """Split text into overlapping word chunks without losing page attribution."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def process_pdf(pdf_file: bytes | BinaryIO, filename: str) -> list[dict[str, Any]]:
    """Return chunk records containing text, source filename, and PDF page."""
    pages = extract_text_from_pdf(pdf_file)
    all_chunks: list[dict[str, Any]] = []

    for page_data in pages:
        for chunk in split_into_chunks(page_data["text"]):
            all_chunks.append(
                {
                    "text": chunk,
                    "source": filename,
                    "page": page_data["page"],
                }
            )

    return all_chunks
