
def reciprocal_rank_fusion(ranked_lists, k=60):
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of ranked chunk lists.
        k: RRF ranking constant.

    Returns:
        Combined chunks ranked by their fused RRF scores.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    fused_scores = {}
    chunk_records = {}

    for ranked_list in ranked_lists:
        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk["metadata"]["chunk_id"]

            score = 1 / (k + rank)

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0) + score
            )

            chunk_records[chunk_id] = chunk

    ranked_chunk_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    results = []

    for chunk_id in ranked_chunk_ids:
        chunk = dict(chunk_records[chunk_id])
        chunk["rrf_score"] = fused_scores[chunk_id]

        results.append(chunk)

    return results


def hybrid_search(
    question,
    collection,
    bm25_index,
    candidate_k=20,
    final_k=5
):
    """
    Retrieve and combine relevant chunks using dense and BM25 search.

    Args:
        question: User's search query.
        collection: ChromaDB vector collection.
        bm25_index: Initialized BM25 index.
        candidate_k: Maximum candidates retrieved by each method.
        final_k: Maximum number of fused results returned.

    Returns:
        Chunks ranked by their combined RRF scores.
    """
    if candidate_k <= 0 or final_k <= 0:
        return []

    # 1. Dense retrieval
    collection_count = collection.count()

    dense_chunks = []

    if collection_count > 0:
        dense_results = collection.query(
            query_texts=[question],
            n_results=min(candidate_k, collection_count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        for i in range(len(dense_results["ids"][0])):
            dense_chunks.append({
                "text": dense_results["documents"][0][i],
                "metadata": dense_results["metadatas"][0][i],
                "dense_distance": dense_results["distances"][0][i]
            })

    # 2. BM25 retrieval
    bm25_results = bm25_index.search(
        question,
        top_k=candidate_k
    )

    # 3. RRF fusion
    fused_results = reciprocal_rank_fusion(
        [dense_chunks, bm25_results]
    )

    # 4. Return final results
    return fused_results[:final_k]
