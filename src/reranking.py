
from sentence_transformers import CrossEncoder


class ChunkReranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        question,
        chunks,
        top_k=5
    ):

        if not chunks:
            return []

        pairs = [
            [question, chunk["text"]]
            for chunk in chunks
        ]

        scores = self.model.predict(pairs)

        ranked_chunks = []

        for chunk, score in zip(chunks, scores):

            result = dict(chunk)

            result["rerank_score"] = float(score)

            ranked_chunks.append(result)

        ranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return ranked_chunks[:top_k]
