from src.bm25_search import BM25Index, tokenize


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


def test_tokenize():
    result = tokenize("Python Machine Learning")

    assert result == ["python", "machine", "learning"]


def test_bm25_initialization():
    index = BM25Index(sample_chunks())

    assert len(index.chunks) == 3
    assert len(index.tokenized_chunks) == 3


def test_bm25_search_returns_results():
    index = BM25Index(sample_chunks())

    results = index.search(
        "Python programming",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["metadata"]["chunk_id"] == "c1"


def test_bm25_result_contains_score():
    index = BM25Index(sample_chunks())

    results = index.search("Python")

    assert "bm25_score" in results[0]
    assert isinstance(results[0]["bm25_score"], float)


def test_bm25_top_k():
    index = BM25Index(sample_chunks())

    results = index.search("machine learning", top_k=1)

    assert len(results) == 1