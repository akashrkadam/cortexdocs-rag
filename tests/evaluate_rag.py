
from __future__ import annotations
import sys

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from src.ingestion import load_pdf_pages
from src.chunking import chunk_pages
from src.vector_store import reset_vector_store, add_chunks
from src.bm25_search import BM25Index
from src.hybrid_search import hybrid_search
from src.retrieval_pipeline import RetrievalPipeline


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation_dataset_50.json"
PDF_DIRECTORY = PROJECT_ROOT / "data" / "pdfs"
RESULTS_PATH = PROJECT_ROOT / "tests" / "evaluation_results.json"

# Separate from the application's regular ChromaDB collection.
EVALUATION_CHROMA_PATH = PROJECT_ROOT / "chroma_db_evaluation"
EVALUATION_COLLECTION = "rag_evaluation_50q"

TOP_K = 5
CANDIDATE_K = 20
DIAGNOSTIC_QUESTION_IDS = {"ML03",
    "ML09",
    "BOY04",
    "BOY12",}

def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError(
            "The evaluation dataset must be a non-empty JSON list."
        )

    required = {"id", "question"}

    for index, item in enumerate(dataset, start=1):
        missing = required - item.keys()

        if missing:
            raise ValueError(
                f"Dataset item {index} is missing: {sorted(missing)}"
            )

        if not item.get("expected_sources") and not item.get(
            "expected_source_pages"
        ):
            raise ValueError(
                f"Dataset item {item['id']} has no expected sources."
            )

    return dataset


def expected_pages_for(
    item: dict[str, Any]
) -> set[tuple[str, int]]:

    records = (
        item.get("expected_sources")
        or item.get("expected_source_pages")
        or []
    )

    return {
        (record["source"], int(record["page"]))
        for record in records
    }


def retrieved_page_pairs(
    chunks: list[dict[str, Any]]
) -> list[tuple[str, int]]:
    """Return unique source/page pairs in retrieval order."""

    ordered = []
    seen = set()

    for chunk in chunks:
        metadata = chunk["metadata"]

        pair = (
            metadata["source"],
            int(metadata["page"])
        )

        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)

    return ordered



def build_candidate_diagnostics(
    candidate_chunks: list[dict[str, Any]],
    scored_chunks: list[dict[str, Any]],
    reranked_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Track every candidate's score and final Top-K position."""

    scores_by_id = {
        chunk["metadata"]["chunk_id"]: chunk["rerank_score"]
        for chunk in scored_chunks
    }

    final_ranks = {
        chunk["metadata"]["chunk_id"]: rank
        for rank, chunk in enumerate(reranked_chunks, start=1)
    }

    diagnostics = []

    for candidate_rank, chunk in enumerate(candidate_chunks, start=1):
        metadata = chunk["metadata"]
        chunk_id = metadata["chunk_id"]

        diagnostics.append({
            "candidate_rank": candidate_rank,
            "chunk_id": chunk_id,
            "source": metadata["source"],
            "page": int(metadata["page"]),
            "rerank_score": scores_by_id.get(chunk_id),
            "final_rank": final_ranks.get(chunk_id),
        })

    return diagnostics

def print_candidate_text_diagnostics(
    question_id: str,
    question: str,
    expected_pages: set[tuple[str, int]],
    candidate_chunks: list[dict[str, Any]],
    scored_chunks: list[dict[str, Any]],
    reranked_chunks: list[dict[str, Any]],
) -> None:
    """Print the text and ranking of every candidate for selected questions."""

    scores_by_id = {
        chunk["metadata"]["chunk_id"]: chunk
        for chunk in scored_chunks
    }

    final_ranks = {
        chunk["metadata"]["chunk_id"]: rank
        for rank, chunk in enumerate(reranked_chunks, start=1)
    }

    print("\n" + "=" * 90)
    print(f"RERANKING DIAGNOSTICS: {question_id}")
    print(f"Question: {question}")
    print(f"Expected pages: {sorted(expected_pages)}")
    print("=" * 90)

    for candidate_rank, chunk in enumerate(candidate_chunks, start=1):
        metadata = chunk["metadata"]
        chunk_id = metadata["chunk_id"]

        pair = (
            metadata["source"],
            int(metadata["page"]),
        )

        scored_chunk = scores_by_id[chunk_id]
        score = scored_chunk["rerank_score"]
        final_rank = final_ranks.get(chunk_id)

        marker = "EXPECTED PAGE" if pair in expected_pages else ""

        text = " ".join(chunk["text"].split())

        print(
            f"\nCandidate rank: {candidate_rank} | "
            f"Rerank score: {score:.4f} | "
            f"Final rank: {final_rank or 'Not in Top 5'}"
        )

        print(
            f"Source: {metadata['source']} | "
            f"Page: {metadata['page']} | "
            f"{marker}"
        )

        print(f"Text: {text[:700]}")

        if len(text) > 700:
            print("... [text truncated]")

def calculate_retrieval_metrics(
    retrieved_chunks: list[dict[str, Any]],
    expected_pages: set[tuple[str, int]],
    k: int,
) -> dict[str, float]:
    """Calculate page-grounded retrieval metrics."""

    top_chunks = retrieved_chunks[:k]

    top_pages = retrieved_page_pairs(top_chunks)

    relevant_pages = set(top_pages) & expected_pages

    precision = (
        len(relevant_pages) / k
        if k > 0 else 0.0
    )

    recall = (
        len(relevant_pages) / len(expected_pages)
        if expected_pages else 0.0
    )

    hit_rate = 1.0 if relevant_pages else 0.0

    # Preserve the original chunk-rank MRR definition.
    reciprocal_rank = 0.0

    for rank, chunk in enumerate(top_chunks, start=1):

        metadata = chunk["metadata"]

        pair = (
            metadata["source"],
            int(metadata["page"])
        )

        if pair in expected_pages:
            reciprocal_rank = 1.0 / rank
            break

    return {
        f"precision@{k}": precision,
        f"recall@{k}": recall,
        f"hit_rate@{k}": hit_rate,
        "reciprocal_rank": reciprocal_rank,
    }


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def resolve_benchmark_pdfs(
    pdf_directory: Path,
    expected_sources: set[str]
) -> dict[str, Path]:

    if not pdf_directory.exists():
        raise FileNotFoundError(
            f"PDF directory not found: {pdf_directory}"
        )

    resolved = {}

    for expected_name in sorted(expected_sources):

        exact_path = pdf_directory / expected_name

        if exact_path.is_file():
            resolved[expected_name] = exact_path
            continue

        # Handle the ML PDF filename difference.
        if expected_name.endswith("-min(1).pdf"):

            alternate_name = expected_name.replace(
                "-min(1).pdf",
                "-min.pdf"
            )

            alternate_path = pdf_directory / alternate_name

            if alternate_path.is_file():
                resolved[expected_name] = alternate_path

    missing = expected_sources - set(resolved)

    if missing:
        raise FileNotFoundError(
            "These benchmark PDFs could not be found:\n"
            + "\n".join(sorted(missing))
            + f"\nChecked folder: {pdf_directory}"
        )

    return resolved


def build_rag(
    pdf_directory: Path,
    benchmark_files: dict[str, Path]
) -> tuple[RetrievalPipeline, int, int]:

    # Create an isolated benchmark directory.
    with tempfile.TemporaryDirectory(
        prefix="rag_benchmark_"
    ) as temporary_dir:

        benchmark_directory = Path(temporary_dir)

        for canonical_name, actual_path in benchmark_files.items():

            shutil.copy2(
                actual_path,
                benchmark_directory / canonical_name
            )

        pages = load_pdf_pages(benchmark_directory)

    if not pages:
        raise RuntimeError(
            f"No readable PDF pages found in {pdf_directory}"
        )

    chunks = chunk_pages(pages)

    if not chunks:
        raise RuntimeError(
            "PDF ingestion completed, but no chunks were created."
        )

    _, collection = reset_vector_store(
        database_path=EVALUATION_CHROMA_PATH,
        collection_name=EVALUATION_COLLECTION,
    )

    add_chunks(collection, chunks)

    bm25_index = BM25Index(chunks)

    retrieval_pipeline = RetrievalPipeline(
        collection=collection,
        bm25_index=bm25_index,
    )

    return retrieval_pipeline, len(pages), len(chunks)


def run_evaluation() -> dict[str, Any]:

    dataset = load_dataset(DATASET_PATH)

    expected_sources = {
        source
        for item in dataset
        for source, _ in expected_pages_for(item)
    }

    # Validate inputs before resetting the evaluation database.
    benchmark_files = resolve_benchmark_pdfs(
        PDF_DIRECTORY,
        expected_sources
    )

    retrieval_pipeline, indexed_page_count, indexed_chunk_count = (
        build_rag(PDF_DIRECTORY, benchmark_files)
    )

    actual_sources = set(benchmark_files)

    results = []

    print(f"Loaded {len(dataset)} evaluation questions.")

    print(
        f"Indexed {len(actual_sources)} PDFs, "
        f"{indexed_page_count} text pages, "
        f"and {indexed_chunk_count} chunks."
    )

    for index, item in enumerate(dataset, start=1):

        question = item["question"]
        expected_pages = expected_pages_for(item)

        print("\n" + "=" * 72)

        print(
            f"[{index}/{len(dataset)}] "
            f"{item['id']}: {question}"
        )

        # -------------------------------------------------------
        # STAGE 1: Hybrid retrieval - Top 20
        # -------------------------------------------------------

        candidate_start = time.perf_counter()

        candidate_chunks = hybrid_search(
            question=question,
            collection=retrieval_pipeline.collection,
            bm25_index=retrieval_pipeline.bm25_index,
            candidate_k=CANDIDATE_K,
            final_k=CANDIDATE_K,
        )

        candidate_elapsed = (
            time.perf_counter() - candidate_start
        )

        # -------------------------------------------------------
        # STAGE 2: Cross-encoder reranking - Top 5
        # -------------------------------------------------------

        
        rerank_start = time.perf_counter()

        # Score all 20 candidates once.
        scored_candidates = retrieval_pipeline.reranker.score_chunks(
            question=question,
            chunks=candidate_chunks,
        )

        # Select the final Top 5 from the scored candidates.
        reranked_chunks = scored_candidates[:TOP_K]

        # Record scores for all candidates, including discarded chunks.
        candidate_diagnostics = build_candidate_diagnostics(
            candidate_chunks,
            scored_candidates,
            reranked_chunks,
        )
        if item["id"] in DIAGNOSTIC_QUESTION_IDS:
            print_candidate_text_diagnostics(
                question_id=item["id"],
                question=question,
                expected_pages=expected_pages,
                candidate_chunks=candidate_chunks,
                scored_chunks=scored_candidates,
                reranked_chunks=reranked_chunks,
            )
        rerank_elapsed = time.perf_counter() - rerank_start

        total_elapsed = candidate_elapsed + rerank_elapsed


        # -------------------------------------------------------
        # Calculate metrics for both stages
        # -------------------------------------------------------

        candidate_metrics = calculate_retrieval_metrics(
            candidate_chunks,
            expected_pages,
            CANDIDATE_K
        )

        final_metrics = calculate_retrieval_metrics(
            reranked_chunks,
            expected_pages,
            TOP_K
        )

        result = {
            "candidate_diagnostics": candidate_diagnostics,
            "id": item["id"],
            "question": question,

            "expected_sources": [
                {
                    "source": source,
                    "page": page
                }
                for source, page in sorted(expected_pages)
            ],

            "retrieved_sources_candidate_k": [
                {
                    "source": source,
                    "page": page
                }
                for source, page in retrieved_page_pairs(
                    candidate_chunks
                )
            ],

            "retrieved_sources_top_k": [
                {
                    "source": source,
                    "page": page
                }
                for source, page in retrieved_page_pairs(
                    reranked_chunks[:TOP_K]
                )
            ],

            # New: metrics before reranking.
            "candidate_retrieval": candidate_metrics,

            # Existing: metrics after reranking.
            "retrieval": final_metrics,

            "candidate_retrieval_time_seconds": candidate_elapsed,

            "reranking_time_seconds": rerank_elapsed,

            "retrieval_time_seconds": total_elapsed,
        }

        results.append(result)

        print(
            "Before reranking (Top 20):",
            candidate_metrics
        )

        print(
            "After reranking (Top 5):",
            final_metrics
        )

        print(
            f"Stage times: "
            f"hybrid={candidate_elapsed:.2f}s, "
            f"reranking={rerank_elapsed:.2f}s, "
            f"total={total_elapsed:.2f}s"
        )

    # -----------------------------------------------------------
    # Final benchmark summary
    # -----------------------------------------------------------

    summary = {
        "total_questions": len(results),
        "top_k": TOP_K,
        "candidate_k": CANDIDATE_K,

        "indexed_pdf_count": len(actual_sources),
        "indexed_text_pages": indexed_page_count,
        "indexed_chunks": indexed_chunk_count,

        # BEFORE RERANKING: Top 20
        f"mean_precision@{CANDIDATE_K}": average([
            row["candidate_retrieval"][
                f"precision@{CANDIDATE_K}"
            ]
            for row in results
        ]),

        f"mean_recall@{CANDIDATE_K}": average([
            row["candidate_retrieval"][
                f"recall@{CANDIDATE_K}"
            ]
            for row in results
        ]),

        f"mean_hit_rate@{CANDIDATE_K}": average([
            row["candidate_retrieval"][
                f"hit_rate@{CANDIDATE_K}"
            ]
            for row in results
        ]),

        f"mrr@{CANDIDATE_K}": average([
            row["candidate_retrieval"]["reciprocal_rank"]
            for row in results
        ]),

        # AFTER RERANKING: Top 5
        f"mean_precision@{TOP_K}": average([
            row["retrieval"][f"precision@{TOP_K}"]
            for row in results
        ]),

        f"mean_recall@{TOP_K}": average([
            row["retrieval"][f"recall@{TOP_K}"]
            for row in results
        ]),

        f"mean_hit_rate@{TOP_K}": average([
            row["retrieval"][f"hit_rate@{TOP_K}"]
            for row in results
        ]),

        "mrr": average([
            row["retrieval"]["reciprocal_rank"]
            for row in results
        ]),

        # Timing
        "mean_candidate_retrieval_time_seconds": average([
            row["candidate_retrieval_time_seconds"]
            for row in results
        ]),

        "mean_reranking_time_seconds": average([
            row["reranking_time_seconds"]
            for row in results
        ]),

        "mean_retrieval_time_seconds": average([
            row["retrieval_time_seconds"]
            for row in results
        ]),
    }

    output = {
        "configuration": {
            "dataset": str(
                DATASET_PATH.relative_to(PROJECT_ROOT)
            ),

            "pdf_directory": str(
                PDF_DIRECTORY.relative_to(PROJECT_ROOT)
            ),

            "top_k": TOP_K,
            "candidate_k": CANDIDATE_K,

            "chroma_path": str(
                EVALUATION_CHROMA_PATH.relative_to(PROJECT_ROOT)
            ),

            "collection": EVALUATION_COLLECTION,
        },

        "summary": summary,
        "results": results,
    }

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with RESULTS_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 72)

    print("FINAL EVALUATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=2
        )
    )

    print(
        f"\nDetailed results saved to: {RESULTS_PATH}"
    )

    return output


if __name__ == "__main__":
    run_evaluation()
