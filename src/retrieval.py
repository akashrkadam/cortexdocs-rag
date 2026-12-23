
def dense_search(collection, question, top_k=5):
    """
    Retrieve the most relevant chunks using dense vector search.

    Args:
        collection: ChromaDB collection containing document chunks.
        question: User's search query.
        top_k: Maximum number of chunks to retrieve.

    Returns:
        List of retrieved chunks containing text, metadata, and distance.
    """
    if top_k <= 0 or collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        chunk = {
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks
