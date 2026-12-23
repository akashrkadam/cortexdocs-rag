# CortexDocs

### Hybrid Retrieval-Augmented Generation for Grounded PDF Question Answering

CortexDocs is a Dockerized document-intelligence application that allows users to upload PDF documents, build a searchable knowledge base, and ask natural-language questions about their content.

It combines **dense vector retrieval**, **BM25 keyword search**, **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder reranking** to retrieve relevant document passages before generating grounded answers using a locally served Llama model.

The project focuses on improving retrieval quality through hybrid search, reranking, automated testing, and quantitative evaluation.

---

## Key Features

- **PDF ingestion:** Extracts text from PDF documents while preserving page-level metadata.
- **Recursive text chunking:** Splits extracted text into overlapping chunks.
- **Dense retrieval:** Uses sentence-transformer embeddings and ChromaDB for semantic search.
- **Keyword retrieval:** Uses BM25 to retrieve passages based on lexical relevance.
- **Hybrid search:** Combines dense and BM25 rankings using Reciprocal Rank Fusion.
- **Cross-Encoder reranking:** Reorders retrieved candidates based on query-passage relevance.
- **Grounded answers:** Uses retrieved document context to generate answers with citations.
- **Streaming responses:** Supports streamed chat responses.
- **Dockerized deployment:** Provides a containerized application environment.
- **Automated testing:** Includes unit tests and retrieval evaluation experiments.

---

## Architecture

```text
                 PDF Documents
                       |
                       v
                PDF Ingestion
                       |
                       v
                Text Extraction
                       |
                       v
                Text Chunking
                       |
                       v
              Embedding Generation
                       |
                       v
                  ChromaDB
                       |
                       |
User Question ----------+
       |
       v
+---------------------------+
|     Hybrid Retrieval      |
|                           |
|  Dense Search             |
|  BM25 Keyword Search      |
+---------------------------+
             |
             v
      Reciprocal Rank
         Fusion
             |
             v
      Candidate Chunks
             |
             v
      Cross-Encoder
         Reranking
             |
             v
       Top-K Context
             |
             v
       Llama 3.2
       (Ollama)
             |
             v
     Grounded Answer
       with Citations
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Frontend | Streamlit |
| Backend API | FastAPI |
| PDF processing | pypdf |
| Text chunking | LangChain Text Splitters |
| Embeddings | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 |
| Hybrid fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Reranker model | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM runtime | Ollama |
| Language model | Llama 3.2 |
| Testing | pytest |
| Deployment | Docker and Docker Compose |

---

## Retrieval Pipeline

CortexDocs uses a multi-stage retrieval pipeline.

### 1. Dense Retrieval

Documents are converted into vector embeddings using `all-MiniLM-L6-v2`.

ChromaDB retrieves semantically similar document chunks for a given question.

### 2. BM25 Keyword Retrieval

BM25 retrieves passages based on keyword overlap and lexical relevance.

This helps retrieve passages containing important terms that may not be represented strongly by semantic similarity alone.

### 3. Reciprocal Rank Fusion

Dense and BM25 results are combined using Reciprocal Rank Fusion (RRF).

RRF combines rankings from multiple retrieval methods without requiring their raw scores to be directly comparable.

### 4. Cross-Encoder Reranking

The retrieved candidates are passed to a Cross-Encoder:

`cross-encoder/ms-marco-MiniLM-L-6-v2`

The model evaluates each question-passage pair and reorders the candidates according to relevance.

### 5. Answer Generation

The highest-ranked passages are supplied as context to the locally served Llama model.

The application uses this context to generate document-grounded responses with source citations.

---

## Project Structure

```text
CortexDocs/
│
├── backend/
│   └── ...
│
├── frontend/
│   └── ...
│
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── retrieval.py
│   ├── bm25_search.py
│   ├── hybrid_search.py
│   └── reranking.py
│
├── tests/
│   ├── __init__.py
│   ├── evaluate_rag.py
│   ├── evaluation_dataset.json
│   ├── evaluation_dataset_50.json
│   ├── evaluation_results.json
│   ├── test_bm25_search.py
│   ├── test_chunking.py
│   ├── test_hybrid_search.py
│   ├── test_ingestion.py
│   ├── test_reranking.py
│   ├── test_retrieval.py
│   └── test_retrieval_pipeline.py
│
├── evaluation_diagnostics/
│   ├── BOY04_candidates.txt
│   ├── BOY12_candidates.txt
│   ├── ML03_candidates.txt
│   └── ML09_candidates.txt
│
├── docker-compose.yml
├── Dockerfile
├── .env.example
├── .gitignore
└── README.md
```

*The tree highlights the main application and evaluation components; consult the repository for the complete file structure.*

---

## Installation and Setup

### Prerequisites

- Python 3.11
- Docker and Docker Compose
- Ollama
- Git

### Clone the Repository

```bash
git clone https://github.com/akashrkadam/cortexdocs-rag.git
cd cortexdocs-rag
```

### Configure Environment Variables

Create a local `.env` file using `.env.example` as a reference.

```bash
cp .env.example .env
```

Configure the required application and model settings in `.env`.

Do not commit your actual `.env` file.

### Run with Docker Compose

```bash
docker compose up --build
```

Use the application URLs and port mappings configured in `docker-compose.yml`.

### Run Tests Locally

Create and activate a virtual environment, install the project's dependencies, and run:

```bash
pytest tests/ -v
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Checks backend health |
| POST | `/index` | Processes PDF documents and indexes their content |
| POST | `/chat` | Sends a question and receives an answer |
| POST | `/chat/stream` | Streams a generated response |
| DELETE | `/documents` | Deletes indexed documents |

**Important:** The current `/index` workflow replaces the active knowledge base with the newly processed document selection. It does not incrementally append new PDFs to the existing knowledge base.

The active retrieval pipeline is maintained in memory. After a backend restart, PDFs need to be processed again.

---

## Retrieval Evaluation

A retrieval-focused benchmark was developed to evaluate the quality of the hybrid retrieval and reranking pipeline.

Unlike an end-to-end answer-generation benchmark, this evaluation measures whether the system retrieves the expected document pages.

### Evaluation Dataset

The benchmark contains **50 manually prepared questions** across three PDF documents:

1. Introduction to Machine Learning with Python
2. The Boy Who Received a Letter from His Future Self
3. The Girl Who Found a Door at the End of the World

Dataset statistics:

| Metric | Value |
|---|---:|
| Evaluation questions | 50 |
| PDF documents | 3 |
| Extracted text pages | 442 |
| Indexed chunks | 1,009 |

The benchmark uses expected source-page annotations to evaluate retrieval results.

### Evaluation Metrics

| Metric | Description |
|---|---|
| Precision@5 | Proportion of the top five retrieved results that match expected pages |
| Recall@5 | Proportion of expected pages retrieved within the top five results |
| Hit Rate@5 | Proportion of questions with at least one expected page in the top five |
| MRR | Mean Reciprocal Rank of the first relevant retrieved chunk |
| Candidate Recall@20 | Proportion of expected pages recovered in the initial top-20 candidate set |
| Candidate Hit Rate@20 | Proportion of questions with at least one expected page in the top-20 candidates |

Page-based metrics deduplicate matching source pages. MRR evaluates the rank of the first relevant chunk.

### Baseline Results

The baseline configuration uses:

**Top 20 candidates → Cross-Encoder reranking → Top 5 results**

| Metric | Result |
|---|---:|
| Precision@5 | 21.20% |
| Recall@5 | 84.33% |
| Hit Rate@5 | 92.00% |
| MRR | 79.80% |
| Candidate Recall@20 | 95.00% |
| Candidate Hit Rate@20 | 98.00% |

Average measured execution times:

| Stage | Average time |
|---|---:|
| Candidate retrieval | 0.028 seconds |
| Cross-Encoder reranking | 0.969 seconds |
| Total retrieval and reranking | 0.997 seconds |

These are measurements from the current evaluation environment and dataset, not guarantees of performance on arbitrary documents.

---

## Retrieval Experiments

Several experiments were conducted to investigate retrieval quality and identify potential improvements.

### Experiment 1: Candidate Retrieval Depth

The initial candidate pool was increased to investigate whether retrieving more passages would improve the chance of finding relevant pages.

| Candidate depth | Candidate Recall | Candidate Hit Rate |
|---|---:|---:|
| Top 20 | 95% | 98% |
| Top 40 | 99% | 100% |
| Top 60 | No further recall improvement | No further hit-rate improvement |

**Observation:** Increasing candidate depth from 20 to 40 improved candidate recall. Increasing it further to 60 did not provide additional recall gains.

### Experiment 2: Top-40 Candidates

The pipeline was evaluated using:

**Top 40 candidates → Cross-Encoder reranking → Top 5 results**

The final retrieval metrics remained unchanged:

| Metric | Result |
|---|---:|
| Precision@5 | 21.20% |
| Recall@5 | 84.33% |
| Hit Rate@5 | 92.00% |
| MRR | 79.80% |

However, reranking time increased to approximately 1.98–2.08 seconds.

**Conclusion:** Increasing the candidate pool to 40 did not improve final Top-5 retrieval quality and increased latency. The Top-20 configuration was retained.

### Experiment 3: Context-Aware Reranking

An experimental reranking approach incorporated neighboring chunks from the same document and page as the candidate passage.

Results:

| Metric | Result |
|---|---:|
| Precision@5 | 20.80% |
| Recall@5 | 82.33% |
| Hit Rate@5 | 90.00% |
| MRR | 80.50% |
| Average reranking time | 1.415 seconds |

**Conclusion:** Context-aware reranking slightly improved MRR but reduced Recall@5 and Hit Rate@5 while increasing execution time. It was therefore not adopted as the production default.

### Query Wording Experiment

Selected questions were tested with alternative wording while keeping the candidate retrieval results fixed.

The experiment showed that query wording can affect reranking performance for individual questions. For example, an alternative wording improved the ranking of the expected page for ML03.

However, the experiment did not identify a universal wording strategy. Some difficult questions continued to have relevant pages in the candidate set without being promoted into the final Top-5 results.

---

## Current Findings

The experiments indicate that:

- Hybrid retrieval successfully recovers most expected pages in its initial candidate set.
- Cross-Encoder reranking is useful for ordering retrieved passages.
- Increasing candidate depth does not necessarily improve final Top-5 results.
- Query wording can influence individual retrieval outcomes.
- Some relevant passages are retrieved but fail to receive sufficiently high reranking scores.
- Further improvements should focus on reranking quality and difficult-query analysis rather than simply increasing candidate depth.

The current default remains **Top 20 candidates followed by Cross-Encoder reranking to Top 5**.

---

## Current Scope and Limitations

- The current indexing workflow replaces the active knowledge base instead of incrementally adding documents.
- The active retrieval pipeline is maintained in memory and requires reprocessing after a backend restart.
- Retrieval benchmark results are based on 50 questions and three evaluation PDFs.
- The benchmark evaluates retrieval quality, not the factual correctness of generated answers.
- The reported performance should not be interpreted as a universal accuracy guarantee.

---

## Future Improvements

- Support incremental PDF indexing and persistent document collections.
- Improve persistence and recovery of the retrieval pipeline.
- Investigate difficult queries where relevant candidates are not promoted by the Cross-Encoder.
- Explore alternative reranking strategies.
- Expand the evaluation dataset with more documents and question types.
- Evaluate end-to-end answer quality, citation correctness, and faithfulness.
- Improve retrieval latency and resource utilization.

---

## Testing

The project includes automated tests covering:

- PDF ingestion
- Text chunking
- BM25 keyword retrieval
- Dense retrieval
- Reciprocal Rank Fusion
- Cross-Encoder reranking
- Retrieval pipeline integration

Latest verified test run:

```text
32 passed in 12.11s
```

Run the complete test suite with:

```bash
pytest tests/ -v
```

---

## License

No license has currently been specified for this repository.