
import re

from rank_bm25 import BM25Okapi


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """Keyword-based document retrieval using BM25."""

    def __init__(self, chunks):
        """
        Initialize the BM25 index.

        Args:
            chunks: List of document chunks containing text and metadata.
        """
        self.chunks = chunks

        self.tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in chunks
        ]

        self.bm25 = (
            BM25Okapi(self.tokenized_chunks)
            if self.tokenized_chunks
            else None
        )

    def search(self, question, top_k=5):
        """
        Retrieve the most relevant chunks for a question.

        Args:
            question: User's search query.
            top_k: Maximum number of results to return.

        Returns:
            List of chunks ranked by BM25 relevance score.
        """
        if self.bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize(question)

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for index in ranked_indices[:top_k]:
            results.append({
                "text": self.chunks[index]["text"],
                "metadata": self.chunks[index]["metadata"],
                "bm25_score": float(scores[index])
            })

        return results
