
import requests

from config import OLLAMA_MODEL, OLLAMA_GENERATE_URL, OLLAMA_TIMEOUT


def rewrite_question(question, history, model=OLLAMA_MODEL):
    """
    Rewrite follow-up questions into standalone search queries.

    Uses recent conversation history and an Ollama model to resolve
    references in the user's latest question.

    Args:
        question: Latest user question.
        history: Previous conversation messages.
        model: Ollama model used for query rewriting.

    Returns:
        Rewritten standalone question, or the original question
        when conversation history is empty or the model returns
        an empty response.
    """
    if not history:
        return question

    conversation = ""

    for message in history[-6:]:
        role = message["role"]
        content = message["content"]

        conversation += f"{role}: {content}\n"

    prompt = f"""
You are a question rewriting assistant.

Use the conversation history to understand
the user's latest question.

Rewrite the latest question as a standalone
search query.

Do not answer the question.
Do not add information that was not mentioned.

Conversation:
{conversation}

Latest question:
{question}

Standalone question:
"""

    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0}
        },
        timeout=OLLAMA_TIMEOUT
    )

    response.raise_for_status()

    rewritten = response.json().get("response", "").strip()

    return rewritten or question
