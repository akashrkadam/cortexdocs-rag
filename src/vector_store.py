
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from config import CHROMA_PATH, CHROMA_COLLECTION, EMBEDDING_MODEL


def _embedding_function(embedding_model):
    """Create a Sentence Transformer embedding function."""
    return SentenceTransformerEmbeddingFunction(
        model_name=embedding_model
    )


def get_vector_store(
    database_path=CHROMA_PATH,
    collection_name=CHROMA_COLLECTION,
    embedding_model=EMBEDDING_MODEL
):
    """
    Connect to the persistent ChromaDB database.

    Create the database directory and collection if they do not exist.

    Returns:
        Tuple containing the ChromaDB client and collection.
    """
    database_path = Path(database_path)
    database_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(database_path))

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=_embedding_function(embedding_model),
        metadata={"description": "PDF knowledge base"}
    )

    return client, collection


def reset_vector_store(
    database_path=CHROMA_PATH,
    collection_name=CHROMA_COLLECTION,
    embedding_model=EMBEDDING_MODEL
):
    """
    Delete the named collection and recreate it empty.

    Returns:
        Tuple containing the ChromaDB client and new collection.
    """
    database_path = Path(database_path)
    database_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(database_path))

    try:
        client.delete_collection(name=collection_name)
    except Exception as error:
        # Ignore only the case where the collection does not exist.
        error_message = str(error).lower()

        if (
            "does not exist" not in error_message
            and "not found" not in error_message
        ):
            raise

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=_embedding_function(embedding_model),
        metadata={"description": "PDF knowledge base"}
    )

    return client, collection


def add_chunks(collection, chunks, batch_size=100):
    """
    Store document chunks in ChromaDB using batch upserts.

    Args:
        collection: ChromaDB collection.
        chunks: List of document chunks with text and metadata.
        batch_size: Maximum number of chunks stored per batch.
    """
    if not chunks:
        return

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]

        ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in batch
        ]

        documents = [
            chunk["text"]
            for chunk in batch
        ]

        metadatas = [
            chunk["metadata"]
            for chunk in batch
        ]

        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

    print(f"Stored {len(chunks)} chunks.")
