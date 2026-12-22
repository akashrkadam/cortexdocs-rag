from unittest.mock import MagicMock

from src.retrieval import dense_search


def test_dense_search_empty_collection():
    collection = MagicMock()
    collection.count.return_value = 0

    result = dense_search(
        collection,
        "What is Python?"
    )

    assert result == []
    collection.query.assert_not_called()


def test_dense_search_returns_chunks():
    collection = MagicMock()

    collection.count.return_value = 2

    collection.query.return_value = {
        "ids": [["c1", "c2"]],
        "documents": [[
            "Python is a programming language",
            "Machine learning uses algorithms"
        ]],
        "metadatas": [[
            {"chunk_id": "c1"},
            {"chunk_id": "c2"}
        ]],
        "distances": [[0.1, 0.3]]
    }

    results = dense_search(
        collection,
        "What is Python?",
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["metadata"]["chunk_id"] == "c1"
    assert results[0]["distance"] == 0.1


def test_dense_search_respects_top_k():
    collection = MagicMock()
    collection.count.return_value = 10

    collection.query.return_value = {
        "ids": [["c1"]],
        "documents": [["Python"]],
        "metadatas": [[{"chunk_id": "c1"}]],
        "distances": [[0.1]]
    }

    dense_search(collection, "Python", top_k=3)

    collection.query.assert_called_once_with(
        query_texts=["Python"],
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )