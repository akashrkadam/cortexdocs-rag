# CortexDocs
### Hybrid Retrieval-Augmented Generation for grounded PDF question answering

CortexDocs is a Dockerized document-intelligence application that lets users upload PDF files, build a searchable knowledge base, and ask natural-language questions about the indexed content.

It combines **dense vector retrieval**, **BM25 keyword search**, **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder reranking** before generating grounded answers with a locally served **Llama 3.2** model through Ollama. A Streamlit interface provides document management and streaming chat, while FastAPI exposes the RAG backend.

> **Project focus:** an end-to-end, locally runnable RAG system with explicit document indexing, hybrid retrieval, reranking, citations, conversational follow-ups, and Docker-based deployment.

---

## Highlights

- **PDF ingestion with page metadata** — extracts text page by page and retains source document and page information.
- **Recursive chunking** — splits extracted text into overlapping chunks (default: 1,000 characters with 150-character overlap).
- **Persistent vector storage** — stores document chunks in ChromaDB using `all-MiniLM-L6-v2` embeddings.
- **Hybrid retrieval** — combines semantic dense retrieval and BM25 keyword retrieval.
- **Reciprocal Rank Fusion** — merges the ranked retrieval results.
- **Cross-Encoder reranking** — reranks candidate chunks for more relevant context.
- **Context-grounded generation** — prompts Llama 3.2 to answer from retrieved document context.
- **Source citations** — formats source references from retrieved chunk metadata.
- **Conversational follow-ups** — uses recent chat history to rewrite follow-up questions.
- **Streaming responses** — streams generated answer tokens from FastAPI to Streamlit.
- **Document lifecycle controls** — explicitly process uploaded PDFs, replace the active knowledge base, or delete indexed documents.
- **Docker Compose** — runs the FastAPI backend and Streamlit frontend as separate services.

## Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit UI]
    UI -->|Upload PDFs / Ask question| API[FastAPI]
    API --> ING[PDF ingestion]
    ING --> CH[Page-aware chunking]
    CH --> EMB[Sentence Transformers embeddings]
    EMB --> DB[(ChromaDB)]

    API --> Q[Question]
    Q --> RW[Question rewriting]
    RW --> D[Dense retrieval]
    RW --> B[BM25 retrieval]
    DB --> D
    D --> RRF[Reciprocal Rank Fusion]
    B --> RRF
    RRF --> CE[Cross-Encoder reranking]
    CE --> CTX[Context preparation + citations]
    CTX --> LLM[Ollama / Llama 3.2]
    LLM -->|Streaming answer| UI
```

### Request flow

1. A user uploads one or more PDFs through Streamlit.
2. FastAPI extracts page text, preserves document/page metadata, and creates overlapping chunks.
3. The backend replaces the active ChromaDB collection with vectors for the newly processed PDFs and builds the BM25 index.
4. For a question, the backend optionally rewrites it using recent conversation history.
5. Dense retrieval and BM25 retrieve candidates; RRF fuses their rankings.
6. A Cross-Encoder reranks the candidates and the best chunks are prepared as context.
7. Ollama generates an answer from the retrieved context. Tokens are streamed to the UI and source references are displayed.

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | Streamlit |
| Backend API | FastAPI, Uvicorn |
| PDF processing | pypdf |
| Chunking | LangChain text splitters |
| Embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector database | ChromaDB (persistent local storage) |
| Keyword retrieval | BM25 (`rank-bm25`) |
| Hybrid ranking | Reciprocal Rank Fusion (RRF) |
| Reranking | Sentence Transformers Cross-Encoder — `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM inference | Ollama — `llama3.2` |
| Containerization | Docker, Docker Compose |

## Repository structure

```text
CortexDocs/
├── app.py                     # Streamlit frontend
├── config.py                  # Central application configuration
├── requirements.txt           # Python dependencies
├── Dockerfile.api             # FastAPI image
├── Dockerfile.streamlit       # Streamlit image
├── docker-compose.yml         # Multi-container orchestration
├── .env.example               # Example environment configuration
├── .gitignore
├── src/
│   ├── api.py                 # FastAPI routes and application lifecycle
│   ├── ingestion.py           # PDF text extraction and page metadata
│   ├── chunking.py            # Recursive chunking
│   ├── vector_store.py        # ChromaDB operations
│   ├── bm25_search.py         # BM25 index and retrieval
│   ├── hybrid_search.py       # Dense + BM25 + RRF
│   ├── reranking.py            # Cross-Encoder reranking
│   ├── retrieval_pipeline.py  # Retrieval orchestration
│   ├── context_builder.py     # Retrieved context preparation
│   ├── query_rewriter.py      # Follow-up question rewriting
│   ├── generation.py          # Ollama answer generation and streaming
│   ├── citations.py           # Source citation formatting
│   └── rag_pipeline.py        # RAG pipeline orchestration
├── tests/
│   ├── evaluation_dataset.json
│   ├── evaluation_results.json
│   └── evaluate_rag.py
├── data/
│   └── pdfs/                  # Runtime PDF storage (not committed)
└── chroma_db/                 # Runtime vector database (not committed)
```

## Prerequisites

Install the following before running the Docker deployment:

- [Git](https://git-scm.com/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Docker Compose
- [Ollama](https://ollama.com/) installed on the host machine
- The `llama3.2` model downloaded in Ollama

Pull the model:

```bash
ollama pull llama3.2
```

Verify that Ollama is running:

```bash
ollama list
```

Ollama's API should be available at `http://localhost:11434`.

## Run with Docker Compose

### 1. Clone the repository

```bash
git clone https://github.com/<YOUR-GITHUB-USERNAME>/cortexdocs-rag.git
cd cortexdocs-rag
```

### 2. Create your environment file

Copy the example file:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

The Docker Compose configuration supplies the container-specific Ollama and API addresses. Review `.env` if you want to change the model or retrieval settings.

### 3. Start the application

```bash
docker compose up --build -d
```

Check the running containers:

```bash
docker compose ps
```

View backend logs:

```bash
docker compose logs -f api
```

### 4. Open the application

| Service | URL |
|---|---|
| Streamlit frontend | http://localhost:8501 |
| FastAPI backend | http://localhost:8000 |
| FastAPI interactive API docs | http://localhost:8000/docs |

### 5. Use CortexDocs

1. Open the Streamlit frontend.
2. Upload one or more PDF files in the sidebar.
3. Select **Process documents** and wait for indexing to finish.
4. Ask questions in the chat area.
5. Expand the source section below an answer to inspect citations.
6. Upload and process another selection to replace the currently indexed knowledge base.

**Document lifecycle:** the backend intentionally does not index files automatically on startup. After a backend restart, upload and process the PDFs again to activate the in-memory retrieval pipeline. The persistent ChromaDB files remain on disk, but the active application session is initialized only by explicit processing.

## Configuration

The `.env.example` file contains the following settings:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_MODEL` | `llama3.2` | Ollama model used for generation |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama API base URL for the Docker API container |
| `API_URL` | `http://api:8000` | FastAPI URL used by the Streamlit container |
| `CHROMA_PATH` | `chroma_db` | Persistent ChromaDB directory |
| `CHROMA_COLLECTION` | `rag_documents` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformers embedding model |
| `CANDIDATE_K` | `20` | Number of retrieval candidates |
| `FINAL_K` | `5` | Number of chunks passed to context preparation |
| `OLLAMA_TIMEOUT` | `300` | Ollama request timeout in seconds |
| `API_TIMEOUT` | `300` | API timeout setting |

### Ollama networking note

In the provided Docker Compose setup, Ollama runs on the host machine and the FastAPI container reaches it through `host.docker.internal:11434`.

On Windows with Docker Desktop, this hostname is normally supported. If the API container cannot reach Ollama:

1. Confirm Ollama is running on the host.
2. Confirm `http://localhost:11434/api/tags` responds on the host.
3. Test connectivity from the API container:

```bash
docker compose exec api python -c "import requests; r=requests.get('http://host.docker.internal:11434/api/tags', timeout=10); print(r.status_code); print(r.text[:500])"
```

Ollama may need to listen on an interface reachable from Docker, and host firewall rules may need to permit the connection. Do not expose the Ollama port to untrusted networks.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Backend and active knowledge-base status |
| `POST` | `/index` | Upload and process PDFs; replaces the active knowledge base |
| `POST` | `/chat` | Generate a non-streaming answer |
| `POST` | `/chat/stream` | Stream answer tokens and final citation metadata |
| `DELETE` | `/documents` | Delete indexed documents and reset the knowledge base |

Open `http://localhost:8000/docs` for the interactive Swagger UI.

## Evaluation

The repository includes an evaluation script and dataset under `tests/`.

Run the evaluation from the project environment after installing the dependencies and preparing the required document knowledge base:

```bash
python tests/evaluate_rag.py
```

The evaluation code reports retrieval and answer-related measurements, including Precision@K, Recall@K, Hit Rate, keyword coverage, citation checks, and response time (depending on the configured evaluation cases).

**Evaluation results depend on the evaluation dataset, source PDFs, model, and runtime environment.** Treat the included result file as an example run, not as a general performance guarantee. Expand the evaluation dataset and verify expected relevant chunks before drawing conclusions about retrieval quality.

## Run locally without Docker (development)

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies:

```bash
python -m venv rag_env
```

**Windows PowerShell**
```powershell
.\rag_env\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source rag_env/bin/activate
```

```bash
pip install -r requirements.txt
```

3. Ensure Ollama is running and `llama3.2` is available.
4. Set local development values in `.env`:

```dotenv
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
API_URL=http://127.0.0.1:8000
CHROMA_PATH=chroma_db
CHROMA_COLLECTION=rag_documents
EMBEDDING_MODEL=all-MiniLM-L6-v2
CANDIDATE_K=20
FINAL_K=5
OLLAMA_TIMEOUT=300
API_TIMEOUT=300
```

5. Start FastAPI in one terminal:

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

6. Start Streamlit in another terminal:

```bash
streamlit run app.py
```

7. Open http://localhost:8501 and upload/process PDFs.

## Current scope and considerations

- The current implementation is designed as a local/single-instance document assistant, not a multi-tenant hosted service.
- The active BM25 index and RAG pipeline are held in FastAPI application memory; restart the backend and process the PDFs again to rebuild the active pipeline.
- The configured PDF extraction uses text extraction through pypdf. Scanned/image-only PDFs may require OCR before their content can be searched.
- The supplied Compose file runs the embedding and reranking components in the API container. Resource needs and first-start model downloads depend on the host machine and network.
- Do not commit private PDFs, `.env` secrets, local ChromaDB files, virtual environments, or generated cache files.

## Roadmap

Potential next improvements:

- Stage-by-stage latency profiling and RAG performance optimization
- Embedding and query-result caching
- Configurable chunking and retrieval parameters
- Better evaluation coverage and regression tests
- OCR support for scanned PDFs
- Authentication, user isolation, and multi-user document workspaces
- Production deployment with observability and resource limits

## Contributing

Contributions, bug reports, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Commit your changes with a clear message.
4. Push the branch and open a Pull Request.

## License

No license has been added yet. If you intend to make this repository public and allow reuse, choose and add an open-source license before publishing.
