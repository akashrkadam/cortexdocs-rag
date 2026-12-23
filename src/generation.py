
from src.query_rewriter import rewrite_question
from src.context_builder import prepare_context
from src.generation import generate_answer
from src.citations import format_citations


class RAGPipeline:
    """Coordinate the complete Retrieval-Augmented Generation workflow."""

    def __init__(self, retrieval_pipeline):
        """
        Initialize the RAG pipeline.

        Args:
            retrieval_pipeline: Hybrid retrieval and reranking pipeline.
        """
        self.retrieval_pipeline = retrieval_pipeline

    def answer(self, question, history=None):
        """
        Generate an answer grounded in retrieved document context.

        Args:
            question: User's original question.
            history: Previous conversation messages.

        Returns:
            Dictionary containing the generated answer, citations,
            source references, retrieved chunks, and search question.
        """
        if history is None:
            history = []

        # Step 1: Rewrite the question using conversation history.
        search_question = rewrite_question(
            question=question,
            history=history
        )

        print("\nRewritten question:")
        print(search_question)

        # Step 2: Retrieve relevant chunks using hybrid search
        # and Cross-Encoder reranking.
        retrieved_chunks = self.retrieval_pipeline.retrieve(
            question=search_question,
            candidate_k=20,
            final_k=5
        )

        # Step 3: Prepare context and source references.
        context, sources = prepare_context(
            retrieved_chunks
        )

        # Step 4: Generate an answer using retrieved context.
        answer = generate_answer(
            question=question,
            context=context,
            history=history
        )

        # Step 5: Convert internal source IDs into PDF citations.
        answer, citations = format_citations(
            answer=answer,
            sources=sources
        )

        # Step 6: Return the complete RAG response.
        return {
            "answer": answer,
            "citations": citations,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "search_question": search_question
        }
