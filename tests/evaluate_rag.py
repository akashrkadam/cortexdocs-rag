
import json
import re
import time
from pathlib import Path

from src.ingestion import load_pdf_pages
from src.chunking import chunk_pages
from src.vector_store import get_vector_store
from src.bm25_search import BM25Index
from src.retrieval_pipeline import RetrievalPipeline
from src.rag_pipeline import RAGPipeline


# =========================================
# CONFIGURATION
# =========================================

DATASET_PATH = Path(
    "tests/evaluation_dataset.json"
)

PDF_DIRECTORY = Path(
    "data/pdfs"
)

TOP_K = 5


# =========================================
# LOAD EVALUATION DATASET
# =========================================

with open(
    DATASET_PATH,
    "r",
    encoding="utf-8"
) as file:

    evaluation_dataset = json.load(file)


# =========================================
# BUILD RETRIEVAL PIPELINE
# =========================================

pages = load_pdf_pages(
    PDF_DIRECTORY
)

chunks = chunk_pages(
    pages
)

client, collection = get_vector_store(
    database_path="chroma_db",
    collection_name="rag_documents"
)

bm25_index = BM25Index(
    chunks
)

retrieval_pipeline = RetrievalPipeline(
    collection=collection,
    bm25_index=bm25_index
)

rag = RAGPipeline(
    retrieval_pipeline=retrieval_pipeline
)


# =========================================
# EVALUATION FUNCTIONS
# =========================================

def get_source_pages(retrieved_chunks):

    source_pages = set()

    for chunk in retrieved_chunks:

        metadata = chunk["metadata"]

        source_pages.add(
            (
                metadata["source"],
                metadata["page"]
            )
        )

    return source_pages


def get_expected_source_pages(item):

    expected_pages = set()

    for source_page in item[
        "expected_source_pages"
    ]:

        expected_pages.add(
            (
                source_page["source"],
                source_page["page"]
            )
        )

    return expected_pages


def calculate_retrieval_metrics(
    retrieved_chunks,
    expected_source_pages
):

    retrieved_pages = get_source_pages(
        retrieved_chunks
    )

    relevant_pages = (
        retrieved_pages & expected_source_pages
    )

    if retrieved_chunks:

        relevant_chunks = sum(
            1
            for chunk in retrieved_chunks
            if (
                chunk["metadata"]["source"],
                chunk["metadata"]["page"]
            ) in expected_source_pages
        )

        precision = (
            relevant_chunks / len(retrieved_chunks)
        )

    else:

        precision = 0.0

    if expected_source_pages:

        recall = (
            len(relevant_pages)
            / len(expected_source_pages)
        )

    else:

        recall = 0.0

    hit_rate = (
        1.0 if relevant_pages else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "hit_rate": hit_rate
    }


def calculate_keyword_coverage(
    answer,
    expected_keywords
):

    answer_lower = answer.lower()

    if not expected_keywords:
        return 1.0

    matched_keywords = sum(
        1
        for keyword in expected_keywords
        if keyword.lower() in answer_lower
    )

    return (
        matched_keywords
        / len(expected_keywords)
    )


def calculate_citation_metrics(
    answer,
    sources,
    expected_source_pages
):

    citation_ids = re.findall(
        r"\[(S\d+)\]",
        answer
    )

    if not citation_ids:

        return {
            "valid_citation_rate": 0.0,
            "expected_page_citation_rate": 0.0
        }

    valid_ids = [
        source_id
        for source_id in citation_ids
        if source_id in sources
    ]

    valid_citation_rate = (
        len(valid_ids) / len(citation_ids)
    )

    cited_pages = set()

    for source_id in valid_ids:

        source = sources[source_id]

        cited_pages.add(
            (
                source["source"],
                source["page"]
            )
        )

    if expected_source_pages:

        matching_pages = (
            cited_pages & expected_source_pages
        )

        expected_page_citation_rate = (
            len(matching_pages)
            / len(expected_source_pages)
        )

    else:

        expected_page_citation_rate = 0.0

    return {
        "valid_citation_rate": valid_citation_rate,
        "expected_page_citation_rate": (
            expected_page_citation_rate
        )
    }


# =========================================
# RUN EVALUATION
# =========================================

all_results = []

for index, item in enumerate(
    evaluation_dataset,
    start=1
):

    question = item["question"]

    expected_source_pages = (
        get_expected_source_pages(item)
    )

    print("\n" + "=" * 60)

    print(
        f"Question {index}: {question}"
    )

    # ---------------------------------
    # Retrieval evaluation
    # ---------------------------------

    retrieved_chunks = (
        retrieval_pipeline.retrieve(
            question=question,
            candidate_k=20,
            final_k=TOP_K
        )
    )

    retrieval_metrics = (
        calculate_retrieval_metrics(
            retrieved_chunks,
            expected_source_pages
        )
    )

    # ---------------------------------
    # End-to-end RAG evaluation
    # ---------------------------------

    start_time = time.time()

    result = rag.answer(
        question=question,
        history=[]
    )

    elapsed_time = (
        time.time() - start_time
    )

    answer = result["answer"]

    # ---------------------------------
    # Answer keyword evaluation
    # ---------------------------------

    keyword_coverage = (
        calculate_keyword_coverage(
            answer,
            item["expected_answer_keywords"]
        )
    )

    # ---------------------------------
    # Citation evaluation
    # ---------------------------------

    citation_metrics = (
        calculate_citation_metrics(
            answer=answer,
            sources=result["sources"],
            expected_source_pages=(
                expected_source_pages
            )
        )
    )

    # ---------------------------------
    # Print results
    # ---------------------------------

    print("\nGenerated answer:")
    print(answer)

    print("\nRetrieval metrics:")
    print(retrieval_metrics)

    print("\nKeyword coverage:")
    print(round(keyword_coverage, 3))

    print("\nCitation metrics:")
    print(citation_metrics)

    print("\nResponse time:")
    print(round(elapsed_time, 2), "seconds"

    )

    # ---------------------------------
    # Store evaluation result
    # ---------------------------------

    evaluation_result = {
        "question": question,
        "answer": answer,
        "retrieval": retrieval_metrics,
        "keyword_coverage": keyword_coverage,
        "citations": citation_metrics,
        "response_time_seconds": elapsed_time
    }

    all_results.append(
        evaluation_result
    )


# =========================================
# SUMMARY
# =========================================

def average(values):

    if not values:
        return 0.0

    return sum(values) / len(values)


summary = {
    "total_questions": len(all_results),

    "average_precision_at_k": average(
        [
            result["retrieval"]["precision"]
            for result in all_results
        ]
    ),

    "average_recall_at_k": average(
        [
            result["retrieval"]["recall"]
            for result in all_results
        ]
    ),

    "average_hit_rate_at_k": average(
        [
            result["retrieval"]["hit_rate"]
            for result in all_results
        ]
    ),

    "average_keyword_coverage": average(
        [
            result["keyword_coverage"]
            for result in all_results
        ]
    ),

    "average_response_time_seconds": average(
        [
            result["response_time_seconds"]
            for result in all_results
        ]
    )
}


print("\n" + "=" * 60)
print("FINAL EVALUATION SUMMARY")
print("=" * 60)

print(
    json.dumps(
        summary,
        indent=4
    )
)

# Save detailed results
with open(
    "tests/evaluation_results.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "summary": summary,
            "results": all_results
        },
        file,
        indent=4
    )

print(
    "\nResults saved to "
    "tests/evaluation_results.json"
)
