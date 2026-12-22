
from pathlib import Path
from collections import Counter

from src.ingestion import load_pdf_pages
from src.chunking import chunk_pages
from src.vector_store import get_vector_store

# 1. Inspect actual PDF files
pdf_dir = Path("data/pdfs")

print("\n--- PDF FILES ---")
for pdf in sorted(pdf_dir.glob("*.pdf")):
    print(pdf.name)

# 2. Extract pages and generate chunks
pages = load_pdf_pages(pdf_dir)
chunks = chunk_pages(pages)

print("\n--- PDF CONTENT SUMMARY ---")
print("Total extracted pages:", len(pages))
print("Total generated chunks:", len(chunks))

print("\nPages per PDF:")
print(Counter(p["metadata"]["source"] for p in pages))

# 3. Inspect existing ChromaDB collection
client, collection = get_vector_store(
    database_path="chroma_db",
    collection_name="rag_documents"
)

stored = collection.get(include=["metadatas"])
stored_metadata = stored["metadatas"] or []

print("\n--- CHROMADB SUMMARY ---")
print("Stored chunk count:", collection.count())

print("\nStored chunks per PDF:")
print(Counter(
    m.get("source", "UNKNOWN")
    for m in stored_metadata
))

print("\nSample stored source/page combinations:")
for item in stored_metadata[:15]:
    print(item.get("source"), item.get("page"))

print("\n--- EXPECTED BENCHMARK SOURCES ---")
print("ML_Notes.pdf is currently referenced in evaluation_dataset.json")
