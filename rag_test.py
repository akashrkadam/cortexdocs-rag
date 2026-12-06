
from src.ingestion import load_pdf_pages
from src.chunking import chunk_pages
from src.vector_store import get_vector_store
from src.bm25_search import BM25Index
from src.retrieval_pipeline import RetrievalPipeline
from src.rag_pipeline import RAGPipeline


# ---------------------------------
# STEP 1: Load and prepare documents
# ---------------------------------

pages = load_pdf_pages("data/pdfs")

chunks = chunk_pages(pages)

print(f"Loaded pages: {len(pages)}")
print(f"Created chunks: {len(chunks)}")


# ---------------------------------
# STEP 2: Connect to ChromaDB
# ---------------------------------

client, collection = get_vector_store(
    database_path="chroma_db",
    collection_name="rag_documents"
)

print(f"ChromaDB chunks: {collection.count()}")


# ---------------------------------
# STEP 3: Build BM25 index
# ---------------------------------

bm25_index = BM25Index(chunks)


# ---------------------------------
# STEP 4: Create retrieval pipeline
# ---------------------------------

retrieval_pipeline = RetrievalPipeline(
    collection=collection,
    bm25_index=bm25_index
)


# ---------------------------------
# STEP 5: Create complete RAG pipeline
# ---------------------------------

rag = RAGPipeline(
    retrieval_pipeline=retrieval_pipeline
)


# ---------------------------------
# STEP 6: Start conversation
# ---------------------------------

history = []

print("\nRAG Chatbot Ready!")
print("Type 'exit' to stop.\n")


while True:

    question = input("You: ").strip()

    if question.lower() in ["exit", "quit"]:
        break

    if not question:
        continue

    # Generate answer
    result = rag.answer(
        question=question,
        history=history
    )

    # Display answer
    print("\nAssistant:")
    print(result["answer"])

    # Display citations
    if result["citations"]:
        print("\nSources:")

        for citation in result["citations"]:
            print("-", citation)

    # Save user question
    history.append({
        "role": "user",
        "content": question
    })

    # Save assistant answer
    history.append({
        "role": "assistant",
        "content": result["answer"]
    })

    print("\n" + "-" * 50)
