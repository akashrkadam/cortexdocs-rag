
from pathlib import Path

from pypdf import PdfReader


def load_pdf_pages(pdf_directory):
    """
    Extract text from PDF files in a directory.

    Each non-empty page is returned as a separate record with
    its source filename, page number, and document ID.

    Args:
        pdf_directory: Directory containing PDF files.

    Returns:
        List of page records containing extracted text and metadata.
    """
    pdf_directory = Path(pdf_directory)

    documents = []

    pdf_files = sorted(pdf_directory.glob("*.pdf"))

    for pdf_path in pdf_files:
        reader = PdfReader(pdf_path)
        document_id = pdf_path.stem

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            record = {
                "text": text,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_number,
                    "document_id": document_id
                }
            }

            documents.append(record)

    return documents
