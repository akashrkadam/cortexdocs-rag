
from sentence_transformers import CrossEncoder


class ChunkReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        self.model = CrossEncoder(model_name)

    def score_chunks(self, question, chunks):
        """Score and rank every candidate without truncating the results."""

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
        """Return only the highest-ranked chunks."""

        if top_k <= 0:
            return []

        scored_chunks = self.score_chunks(question, chunks)

        return scored_chunks[:top_k]
