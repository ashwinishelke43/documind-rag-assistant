from io import BytesIO
from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
    """Extract readable text page by page, retaining original page numbers."""
    stream = BytesIO(pdf_file) if isinstance(pdf_file, (bytes, bytearray)) else pdf_file
    reader = PdfReader(stream)
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({"text": text.strip(), "page": page_number})
    return pages


def split_into_chunks(text, chunk_size=180, overlap=35):
    """Split text into overlapping word chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def process_pdf(pdf_file, filename):
    """Extract PDF text and attach filename/page metadata to every chunk."""
    pages = extract_text_from_pdf(pdf_file)
    all_chunks = []
    for page_data in pages:
        for chunk in split_into_chunks(page_data["text"]):
            all_chunks.append({
                "text": chunk,
                "source": filename,
                "page": page_data["page"],
            })
    return all_chunks
