
import re

def format_citations(answer, sources):
    source_ids = re.findall(
        r"\[(S\d+)\]",
        answer
    )

    # Remove duplicate citation IDs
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
