
from sentence_transformers import CrossEncoder


class ChunkReranker:
    """Rerank retrieved document chunks using a Cross-Encoder model."""

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        """
        Initialize the Cross-Encoder model.

        Args:
            model_name: Hugging Face Cross-Encoder model identifier.
        """
        self.model = CrossEncoder(model_name)

    def score_chunks(self, question, chunks):
        """
        Score and rank every candidate without truncating results.

        Args:
            question: User's search query.
            chunks: Candidate document chunks.

        Returns:
            All chunks sorted by Cross-Encoder relevance score.
        """
        if not chunks:
            return []

        pairs = [
            [question, chunk["text"]]
            for chunk in chunks
        ]

        scores = self.model.predict(pairs)

        if len(scores) != len(chunks):
            raise ValueError(
                f"Expected {len(chunks)} scores, "
                f"but received {len(scores)}."
            )

        scored_chunks = []

        for chunk, score in zip(chunks, scores):
            result = dict(chunk)
            result["rerank_score"] = float(score)
            scored_chunks.append(result)

        scored_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return scored_chunks

    def rerank(self, question, chunks, top_k=5):
        """
        Return the highest-ranked chunks.

        Args:
            question: User's search query.
            chunks: Candidate document chunks.
            top_k: Maximum number of chunks to return.

        Returns:
            Top-ranked chunks.
        """
        if top_k <= 0:
            return []

        scored_chunks = self.score_chunks(question, chunks)

        return scored_chunks[:top_k]
