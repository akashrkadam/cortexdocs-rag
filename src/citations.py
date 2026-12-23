
import re


def format_citations(answer, sources):
    """
    Convert internal source IDs into readable PDF citations.

    Extracts citation IDs from the generated answer, removes duplicates,
    and maps valid IDs to their corresponding PDF filenames and pages.

    Args:
        answer: Generated answer containing source IDs such as [S1].
        sources: Dictionary mapping source IDs to PDF metadata.

    Returns:
        Tuple containing the original answer and formatted citations.
    """
    source_ids = re.findall(
        r"\[(S\d+)\]",
        answer
    )

    # Remove duplicate citation IDs while preserving their order.
    source_ids = list(dict.fromkeys(source_ids))

    citations = []

    for source_id in source_ids:
        if source_id not in sources:
            continue

        source = sources[source_id]

        citation = (
            f"[{source['source']}, "
            f"Page {source['page']}]"
        )

        citations.append(citation)

    return answer, citations
