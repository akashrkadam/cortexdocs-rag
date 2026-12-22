from unittest.mock import MagicMock, patch

from src.retrieval_pipeline import RetrievalPipeline


def test_retrieval_pipeline_initialization():
    collection = MagicMock()
    bm25_index = MagicMock()

    with patch("src.retrieval_pipeline.ChunkReranker"):
        pipeline = RetrievalPipeline(
            collection,
            bm25_index
        )

    assert pipeline.collection is collection
    assert pipeline.bm25_index is bm25_index


@patch("src.retrieval_pipeline.ChunkReranker")
@patch("src.retrieval_pipeline.hybrid_search")
def test_retrieval_pipeline(mock_hybrid, mock_reranker):

    candidates = [
        {
            "text": "Python programming",
            "metadata": {"chunk_id": "c1"}
        }
    ]

    expected = [
        {
            "text": "Python programming",
            "metadata": {"chunk_id": "c1"},
            "rerank_score": 0.95
        }
    ]

    mock_hybrid.return_value = candidates

    reranker_instance = mock_reranker.return_value
    reranker_instance.rerank.return_value = expected

    pipeline = RetrievalPipeline(
        MagicMock(),
        MagicMock()
    )

    result = pipeline.retrieve(
        question="What is Python?",
        candidate_k=20,
        final_k=5
    )

    assert result == expected

    mock_hybrid.assert_called_once()

    reranker_instance.rerank.assert_called_once_with(
        question="What is Python?",
        chunks=candidates,
        top_k=5
    )


@patch("src.retrieval_pipeline.ChunkReranker")
@patch("src.retrieval_pipeline.hybrid_search")
def test_pipeline_handles_no_candidates(
    mock_hybrid,
    mock_reranker
):
    mock_hybrid.return_value = []

    reranker_instance = mock_reranker.return_value
    reranker_instance.rerank.return_value = []

    pipeline = RetrievalPipeline(
        MagicMock(),
        MagicMock()
    )

    result = pipeline.retrieve("Unknown question")

    assert result == []

    reranker_instance.rerank.assert_called_once()