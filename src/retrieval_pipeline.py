
from src.hybrid_search import hybrid_search
from src.reranking import ChunkReranker


class RetrievalPipeline:

    def __init__(
        self,
        collection,
        bm25_index
    ):

        self.collection = collection
        self.bm25_index = bm25_index

        self.reranker = ChunkReranker()

    def retrieve(
        self,
        question,
        candidate_k=20,
        final_k=5
    ):

        # Stage 1: Hybrid retrieval
        candidates = hybrid_search(
            question=question,
            collection=self.collection,
            bm25_index=self.bm25_index,
            candidate_k=candidate_k,
            final_k=candidate_k
        )

        # Stage 2: Cross-Encoder reranking
        reranked_chunks = self.reranker.rerank(
            question=question,
            chunks=candidates,
            top_k=final_k
        )

        return reranked_chunks