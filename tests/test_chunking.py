from src.chunking import chunk_pages


def sample_pages():
    return [
        {
            "text": "This is a sample document. " * 100,
            "metadata": {
                "source": "sample.pdf",
                "page": 1,
                "document_id": "sample"
            }
        }
    ]


def test_chunk_pages_returns_chunks():
    chunks = chunk_pages(
        sample_pages(),
        chunk_size=200,
        chunk_overlap=30
    )

    assert len(chunks) > 1


def test_chunk_size_is_respected():
    chunks = chunk_pages(
        sample_pages(),
        chunk_size=200,
        chunk_overlap=30
    )

    for chunk in chunks:
        assert len(chunk["text"]) <= 200


def test_chunk_metadata_is_preserved():
    chunks = chunk_pages(sample_pages())

    for chunk in chunks:
        metadata = chunk["metadata"]

        assert metadata["source"] == "sample.pdf"
        assert metadata["page"] == 1
        assert metadata["document_id"] == "sample"


def test_chunk_ids_are_unique():
    chunks = chunk_pages(sample_pages())

    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_indices_are_sequential():
    chunks = chunk_pages(sample_pages())

    indices = [
        chunk["metadata"]["chunk_index"]
        for chunk in chunks
    ]

    assert indices == list(range(len(chunks)))


def test_empty_input():
    assert chunk_pages([]) == []