"""
Step 5: ask the language model to answer using ONLY the retrieved text.

The instruction "only use the context, and cite the page" is what makes this
RAG rather than a model guessing from memory.
"""

import requests

from src.config import GENERATION_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL


class LLMError(RuntimeError):
    """The language model call failed. The message is safe to show to a user."""


SYSTEM_PROMPT = (
    "You are a careful assistant that answers questions about a PDF document. "
    "Use ONLY the context given below. If the context does not contain the "
    "answer, say so plainly instead of guessing. After each claim, cite the "
    "page it came from in the form [Page N]."
)

# Plain-English messages for the errors people actually run into.
FRIENDLY_ERRORS = {
    401: "The language model rejected the API key. Check OPENAI_API_KEY.",
    402: "The language model provider says your credits have run out.",
    404: "The language model was not found. Check GENERATION_MODEL.",
    429: "The language model is rate limited right now. Wait a minute and try again.",
}


def build_context(hits: list[dict]) -> str:
    """Number the retrieved chunks by page so the model can cite them."""
    parts = [f"[Page {h['page']}] (from {h['source']})\n{h['text']}" for h in hits]
    return "\n\n".join(parts)


def generate_answer(question: str, hits: list[dict]) -> str:
    if not OPENAI_API_KEY:
        raise LLMError("OPENAI_API_KEY is not set on the server.")

    user_prompt = f"Context:\n{build_context(hits)}\n\nQuestion: {question}"

    try:
        response = requests.post(
            f"{OPENAI_BASE_URL}/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={
                "model": GENERATION_MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,  # low = factual and consistent
            },
            timeout=60,
        )
    except requests.RequestException as err:
        raise LLMError(f"Could not reach the language model ({type(err).__name__}).") from err

    if response.status_code != 200:
        raise LLMError(
            FRIENDLY_ERRORS.get(
                response.status_code,
                f"The language model returned an error (HTTP {response.status_code}).",
            )
        )

    try:
        return response.json()["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError) as err:
        raise LLMError("The language model sent back an unexpected reply.") from err
