import json
import logging
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Literal

from config import BASE_DIR, CANDIDATE_K, FINAL_K, CHROMA_PATH, CHROMA_COLLECTION
from src.ingestion import load_pdf_pages
from src.chunking import chunk_pages
from src.vector_store import get_vector_store, add_chunks, reset_vector_store
from src.bm25_search import BM25Index
from src.retrieval_pipeline import RetrievalPipeline
from src.rag_pipeline import RAGPipeline
from src.query_rewriter import rewrite_question
from src.context_builder import prepare_context
from src.generation import generate_answer_stream
from src.citations import format_citations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

PDF_DIRECTORY = BASE_DIR / "data" / "pdfs"
CHROMA_DIRECTORY = CHROMA_PATH


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    search_question: str


class HealthResponse(BaseModel):
    status: str
    knowledge_base_ready: bool
    indexed_chunks: int
    indexed_pages: int
    indexed_documents: list[str]


class IndexResponse(BaseModel):
    message: str
    documents: list[str]
    pages: int
    chunks: int


class DeleteResponse(BaseModel):
    message: str


def build_rag_pipeline_from_chunks(chunks):
    """Build retrieval components only from the explicitly indexed upload."""
    if not chunks:
        return None

    _, collection = get_vector_store(
        database_path=CHROMA_DIRECTORY,
        collection_name=CHROMA_COLLECTION
    )
    bm25_index = BM25Index(chunks)
    retrieval_pipeline = RetrievalPipeline(
        collection=collection,
        bm25_index=bm25_index
    )
    return RAGPipeline(retrieval_pipeline=retrieval_pipeline)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Deliberately do not scan data/pdfs or load the persistent collection here.
    # A knowledge base becomes active only after the user explicitly processes PDFs.
    app.state.rag = None
    app.state.indexed_chunks = 0
    app.state.indexed_pages = 0
    app.state.indexed_documents = []
    PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)

    logger.info("RAG API started. Waiting for PDFs to be uploaded and processed.")
    yield
    logger.info("RAG API shutting down.")


app = FastAPI(
    title="RAG API",
    description="API for querying explicitly uploaded PDF documents.",
    version="1.1.0",
    lifespan=lifespan
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {
        "status": "ok",
        "knowledge_base_ready": app.state.rag is not None,
        "indexed_chunks": app.state.indexed_chunks,
        "indexed_pages": app.state.indexed_pages,
        "indexed_documents": app.state.indexed_documents
    }



@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if app.state.rag is None:
        raise HTTPException(
            status_code=409,
            detail="No documents are indexed. Upload and process PDF documents first."
        )

    history = [message.model_dump() for message in request.history]

    try:
        result = app.state.rag.answer(
            question=request.question,
            history=history
        )

    except requests.exceptions.Timeout:
        logger.exception("RAG request timed out")
        raise HTTPException(
            status_code=504,
            detail="The AI service timed out. Please try again."
        )

    except requests.exceptions.RequestException:
        logger.exception("Could not connect to Ollama")
        raise HTTPException(
            status_code=503,
            detail="The AI model is unavailable. Check that Ollama is running."
        )

    except Exception:
        logger.exception("RAG request failed")
        raise HTTPException(
            status_code=500,
            detail="The RAG service could not generate an answer. Check the API logs."
        )

    return {
        "answer": result["answer"],
        "citations": result["citations"],
        "search_question": result["search_question"]
    }


@app.post("/chat/stream")
def chat_stream(request: ChatRequest):
    if app.state.rag is None:
        raise HTTPException(
            status_code=409,
            detail="No documents are indexed. Upload and process PDF documents first."
        )

    history = [message.model_dump() for message in request.history]

    # Retrieval happens before streaming, so report failures as a clear HTTP error.
    try:
        search_question = rewrite_question(
            question=request.question,
            history=history
        )
        retrieved_chunks = app.state.rag.retrieval_pipeline.retrieve(
            question=search_question,
            candidate_k=CANDIDATE_K,
            final_k=FINAL_K
        )
        if not retrieved_chunks:
            context, sources = "", {}
        else:
            context, sources = prepare_context(retrieved_chunks)
    except requests.exceptions.Timeout:
        logger.exception("Timed out while preparing RAG request")
        raise HTTPException(status_code=504, detail="The AI service timed out. Please try again.")
    except requests.exceptions.RequestException:
        logger.exception("Could not connect to Ollama while preparing RAG request")
        raise HTTPException(status_code=503, detail="The AI model is unavailable. Check that Ollama is running.")
    except Exception:
        logger.exception("Failed to retrieve context")
        raise HTTPException(status_code=500, detail="The document retrieval step failed. Check the API logs.")

    def event_stream():
        answer_parts = []
        try:
            for token in generate_answer_stream(
                question=request.question,
                context=context,
                history=history
            ):
                answer_parts.append(token)
                yield json.dumps(
                    {"type": "token", "content": token},
                    ensure_ascii=False
                ) + "\n"

            full_answer = "".join(answer_parts)
            _, citations = format_citations(
                answer=full_answer,
                sources=sources
            )
            yield json.dumps(
                {
                    "type": "final",
                    "citations": citations,
                    "sources": sources,
                    "search_question": search_question
                },
                ensure_ascii=False
            ) + "\n"

        except requests.exceptions.Timeout:
            logger.exception("LLM generation timed out")
            yield json.dumps({
                "type": "error",
                "message": "The AI model took too long to respond. Please try again."
            }) + "\n"
        except requests.exceptions.RequestException:
            logger.exception("Ollama generation request failed")
            yield json.dumps({
                "type": "error",
                "message": "The AI model is unavailable. Check that Ollama is running."
            }) + "\n"
        except Exception:
            logger.exception("Streaming RAG request failed")
            yield json.dumps({
                "type": "error",
                "message": "The RAG service encountered an error. Please try again."
            }) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.post("/index", response_model=IndexResponse)
async def index_pdfs(files: list[UploadFile] = File(...)):
    """
    Replace the active knowledge base with exactly the PDFs in this request.
    Existing PDFs and ChromaDB records are removed to prevent stale retrieval.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Select at least one PDF.")

    staging_directory = PDF_DIRECTORY.parent / "_pdf_upload_staging"
    if staging_directory.exists():
        shutil.rmtree(staging_directory)
    staging_directory.mkdir(parents=True, exist_ok=True)

    uploaded_names = []
    try:
        for uploaded_file in files:
            filename = Path(uploaded_file.filename or "").name
            if not filename or not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported.")
            if filename in uploaded_names:
                raise HTTPException(status_code=400, detail=f"Duplicate filename: {filename}")

            content = await uploaded_file.read()
            if not content:
                raise HTTPException(status_code=400, detail=f"{filename} is empty.")

            (staging_directory / filename).write_bytes(content)
            uploaded_names.append(filename)

        pages = load_pdf_pages(staging_directory)
        if not pages:
            raise HTTPException(
                status_code=400,
                detail="No readable PDF pages were found in the uploaded documents."
            )

        chunks = chunk_pages(pages)
        if not chunks:
            raise HTTPException(status_code=400, detail="No text chunks could be created from these PDFs.")

        # Prepare the replacement PDF folder.
        PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
        for old_pdf in PDF_DIRECTORY.glob("*.pdf"):
            old_pdf.unlink()
        for filename in uploaded_names:
            shutil.move(
                str(staging_directory / filename),
                str(PDF_DIRECTORY / filename)
            )

        # Delete the previous persistent collection, then create a clean one.
        _, collection = reset_vector_store(
            database_path=CHROMA_DIRECTORY,
            collection_name=CHROMA_COLLECTION
        )
        add_chunks(collection=collection, chunks=chunks)

        new_rag = build_rag_pipeline_from_chunks(chunks)
        if new_rag is None:
            raise RuntimeError("The knowledge base could not be initialized.")

        app.state.rag = new_rag
        app.state.indexed_chunks = len(chunks)
        app.state.indexed_pages = len(pages)
        app.state.indexed_documents = uploaded_names

        logger.info(
            "Indexed %s documents, %s pages and %s chunks",
            len(uploaded_names), len(pages), len(chunks)
        )
        return {
            "message": "PDFs indexed successfully. Previous knowledge-base data was replaced.",
            "documents": uploaded_names,
            "pages": len(pages),
            "chunks": len(chunks)
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("PDF indexing failed")
        raise HTTPException(status_code=500, detail="PDF indexing failed. Check the API logs.")
    finally:
        if staging_directory.exists():
            shutil.rmtree(staging_directory, ignore_errors=True)


@app.delete("/documents", response_model=DeleteResponse)
def delete_documents():
    """Delete all indexed documents and their persistent vector records."""
    try:
        reset_vector_store(
            database_path=CHROMA_DIRECTORY,
            collection_name=CHROMA_COLLECTION
        )
        PDF_DIRECTORY.mkdir(parents=True, exist_ok=True)
        for pdf_file in PDF_DIRECTORY.glob("*.pdf"):
            pdf_file.unlink()

        app.state.rag = None
        app.state.indexed_chunks = 0
        app.state.indexed_pages = 0
        app.state.indexed_documents = []

        return {"message": "All indexed documents and knowledge-base records were deleted."}
    except Exception:
        logger.exception("Failed to delete the knowledge base")
        raise HTTPException(status_code=500, detail="Could not delete the knowledge base. Check the API logs.")
