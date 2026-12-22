from src.hybrid_search import reciprocal_rank_fusion


def make_chunk(chunk_id, text):
    return {
        "text": text,
        "metadata": {
            "chunk_id": chunk_id
        }
    }


def test_rrf_combines_rankings():

    dense = [
        make_chunk("c1", "Python programming"),
        make_chunk("c2", "Machine learning"),
    ]

    bm25 = [
        make_chunk("c2", "Machine learning"),
        make_chunk("c1", "Python programming"),
    ]

    results = reciprocal_rank_fusion(
        [dense, bm25]
    )

    assert len(results) == 2

    # Both chunks have equal reciprocal-rank scores.
    assert results[0]["rrf_score"] == results[1]["rrf_score"]


def test_rrf_prefers_consistently_ranked_chunks():

    dense = [
        make_chunk("c1", "Python"),
        make_chunk("c2", "Java"),
    ]

    bm25 = [
        make_chunk("c1", "Python"),
        make_chunk("c3", "Machine learning"),
    ]

    results = reciprocal_rank_fusion(
        [dense, bm25]
    )

    assert results[0]["metadata"]["chunk_id"] == "c1"


def test_rrf_scores_are_positive():

    results = reciprocal_rank_fusion([
        [make_chunk("c1", "Python")]
    ])

    assert results[0]["rrf_score"] > 0


def test_rrf_empty_results():

    assert reciprocal_rank_fusion([]) == []


def test_rrf_preserves_chunk_text():

    results = reciprocal_rank_fusion([
        [make_chunk("c1", "Python programming")]
    ])

    assert results[0]["text"] == "Python programming"