
from src.query_rewriter import rewrite_question
from src.context_builder import prepare_context
from src.generation import generate_answer
from src.citations import format_citations


class RAGPipeline:

    def __init__(self, retrieval_pipeline):
        """
        retrieval_pipeline is your existing
        hybrid retrieval + reranking pipeline.
        """

        self.retrieval_pipeline = retrieval_pipeline

    def answer(self, question, history=None):

        if history is None:
            history = []

        # ---------------------------------
        # STEP 1: Rewrite the question
        # ---------------------------------

        search_question = rewrite_question(
            question=question,
            history=history
        )

        print("\nRewritten question:")
        print(search_question)

        # ---------------------------------
        # STEP 2: Retrieve relevant chunks
        # ---------------------------------

        retrieved_chunks = self.retrieval_pipeline.retrieve(
            question=search_question,
            candidate_k=20,
            final_k=5
        )

        # ---------------------------------
        # STEP 3: Prepare context
        # ---------------------------------

        context, sources = prepare_context(
            retrieved_chunks
        )

        # ---------------------------------
        # STEP 4: Generate grounded answer
        # ---------------------------------

        answer = generate_answer(
            question=question,
            context=context,
            history=history
        )

        # ---------------------------------
        # STEP 5: Format citations
        # ---------------------------------

        answer, citations = format_citations(
            answer=answer,
            sources=sources
        )

        # ---------------------------------
        # STEP 6: Return results
        # ---------------------------------

        return {
            "answer": answer,
            "citations": citations,
            "sources": sources,
            "retrieved_chunks": retrieved_chunks,
            "search_question": search_question
        }
