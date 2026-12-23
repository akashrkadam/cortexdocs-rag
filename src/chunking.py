
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_pages(pages, chunk_size=1000, chunk_overlap=150):
    """
    Split PDF pages into overlapping text chunks.

    Args:
        pages: List of pages containing text and metadata.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List of chunks containing text and metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = []

    for page in pages:
        text = page["text"]
        metadata = page["metadata"]

        split_documents = splitter.create_documents(
            texts=[text],
            metadatas=[metadata]
        )

        for chunk_index, document in enumerate(split_documents):
            chunk_metadata = dict(document.metadata)

            chunk_metadata["chunk_index"] = chunk_index
            chunk_metadata["chunk_id"] = (
                f"{metadata['document_id']}"
                f"_p{metadata['page']:04d}"
                f"_c{chunk_index:03d}"
            )

            chunks.append({
                "text": document.page_content,
                "metadata": chunk_metadata
            })

    return chunks
