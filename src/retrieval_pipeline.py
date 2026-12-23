
from src.hybrid_search import hybrid_search
from src.reranking import ChunkReranker


class RetrievalPipeline:
    """Coordinate hybrid retrieval and Cross-Encoder reranking."""

    def __init__(self, collection, bm25_index):
        """
        Initialize the retrieval pipeline.

        Args:
            collection: ChromaDB vector collection.
            bm25_index: Initialized BM25 keyword index.
        """
        self.collection = collection
        self.bm25_index = bm25_index

        self.reranker = ChunkReranker()

    def retrieve(self, question, candidate_k=20, final_k=5):
        """
        Retrieve and rerank relevant document chunks.

        Args:
            question: User's search query.
            candidate_k: Number of hybrid retrieval candidates.
            final_k: Number of final reranked chunks.

        Returns:
            Top-ranked document chunks.
        """
        if candidate_k <= 0 or final_k <= 0:
            return []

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
