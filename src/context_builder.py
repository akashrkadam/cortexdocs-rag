
def prepare_context(chunks):
    """
    Build LLM context and source references from retrieved chunks.

    Chunks from the same PDF page share a source ID.

    Args:
        chunks: Retrieved document chunks containing text and metadata.

    Returns:
        Tuple containing the formatted context string and source mapping.
    """
    context_parts = []
    sources = {}

    source_lookup = {}
    next_source_number = 1

    for chunk in chunks:
        metadata = chunk["metadata"]

        source = metadata["source"]
        page = metadata["page"]

        # A source is uniquely identified by PDF + page.
        source_key = (source, page)

        if source_key not in source_lookup:
            source_id = f"S{next_source_number}"
            next_source_number += 1

            source_lookup[source_key] = source_id

            sources[source_id] = {
                "source": source,
                "page": page
            }

        source_id = source_lookup[source_key]

        context_part = (
            f"[{source_id}]\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content:\n"
            f"{chunk['text']}"
        )

        context_parts.append(context_part)

    context = "\n\n".join(context_parts)

    return context, sources
