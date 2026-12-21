
from pypdf import PdfReader


def extract_text_from_pdf(pdf_file):
    """
    Extract text from a PDF file page by page.
    Returns a list containing page text and page numbers.
    """
    reader = PdfReader(pdf_file)
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "text": text.strip(),
                "page": page_number
            })

    return pages


def split_into_chunks(text, chunk_size=500, overlap=100):
    """
    Split text into smaller chunks with a small overlap.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def process_pdf(pdf_file, filename):
    """
    Extract PDF text and create chunks with source information.
    """
    pages = extract_text_from_pdf(pdf_file)
    all_chunks = []

    for page_data in pages:
        chunks = split_into_chunks(page_data["text"])

        for chunk in chunks:
            all_chunks.append({
                "text": chunk,
                "source": filename,
                "page": page_data["page"]
            })

    return all_chunks
