
def reciprocal_rank_fusion(
    ranked_lists,
    k=60
):
    fused_scores = {}
    chunk_records = {}

    for ranked_list in ranked_lists:

        for rank, chunk in enumerate(
            ranked_list,
            start=1
        ):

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
    # 1. Dense retrieval
    dense_results = collection.query(
        query_texts=[question],
        n_results=min(candidate_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    dense_chunks = []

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
