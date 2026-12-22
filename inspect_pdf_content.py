
from src.ingestion import load_pdf_pages
from pathlib import Path

pages = load_pdf_pages(Path("data/pdfs"))

for item in pages:
    metadata = item["metadata"]

    print("\n" + "=" * 80)
    print(f"PDF: {metadata['source']}")
    print(f"PAGE: {metadata['page']}")
    print("=" * 80)

    print(item["text"])
