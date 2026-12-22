from unittest.mock import MagicMock, patch

from src.reranking import ChunkReranker


def sample_chunks():
    return [
        {
            "text": "Python is a programming language",
            "metadata": {"chunk_id": "c1"}
        },
        {
            "text": "Machine learning uses algorithms",
            "metadata": {"chunk_id": "c2"}
        },
        {
            "text": "Python supports machine learning",
            "metadata": {"chunk_id": "c3"}
        }
    ]


@patch("src.reranking.CrossEncoder")
def test_reranker_initialization(mock_encoder):
    reranker = ChunkReranker()

    mock_encoder.assert_called_once_with(
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )


@patch("src.reranking.CrossEncoder")
def test_reranker_sorts_by_score(mock_encoder):
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.2, 0.9, 0.5]

    mock_encoder.return_value = mock_model

    reranker = ChunkReranker()
    results = reranker.rerank(
        "What is machine learning?",
        sample_chunks(),
        top_k=3
    )

    assert results[0]["metadata"]["chunk_id"] == "c2"
    assert results[1]["metadata"]["chunk_id"] == "c3"
    assert results[2]["metadata"]["chunk_id"] == "c1"


@patch("src.reranking.CrossEncoder")
def test_reranker_top_k(mock_encoder):
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.2, 0.9, 0.5]

    mock_encoder.return_value = mock_model

    reranker = ChunkReranker()

    results = reranker.rerank(
        "Python",
        sample_chunks(),
        top_k=2
    )

    assert len(results) == 2


@patch("src.reranking.CrossEncoder")
def test_reranker_empty_chunks(mock_encoder):
    reranker = ChunkReranker()

    results = reranker.rerank(
        "Python",
        [],
        top_k=5
    )

    assert results == []
    mock_encoder.return_value.predict.assert_not_called()


@patch("src.reranking.CrossEncoder")
def test_reranker_receives_question_chunk_pairs(mock_encoder):
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.5, 0.8, 0.3]

    mock_encoder.return_value = mock_model

    reranker = ChunkReranker()
    chunks = sample_chunks()

    reranker.rerank(
        "What is Python?",
        chunks
    )

    pairs = [
        ["What is Python?", chunk["text"]]
        for chunk in chunks
    ]

    mock_model.predict.assert_called_once_with(pairs)


@patch("src.reranking.CrossEncoder")
def test_rerank_scores_are_floats(mock_encoder):
    mock_model = MagicMock()
    mock_model.predict.return_value = [1, 2, 3]

    mock_encoder.return_value = mock_model

    reranker = ChunkReranker()
    results = reranker.rerank("Python", sample_chunks())

    assert all(
        isinstance(chunk["rerank_score"], float)
        for chunk in results
    )