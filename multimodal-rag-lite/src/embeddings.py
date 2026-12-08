"""
Step 2: turn text into vectors (lists of numbers) so we can measure how close
in meaning two pieces of text are.

We use fastembed, which runs a small BGE model through ONNX. Compared with
PyTorch it needs a fraction of the memory, which is the whole reason this
version can run on a free 512 MB server.
"""

import threading

import numpy as np

from src.config import EMBED_CACHE_DIR, EMBED_MODEL

_model = None
_model_lock = threading.Lock()


def _get_model():
    """Load the model once and reuse it. The lock stops two requests from
    loading it twice at the same time, which would double the memory use."""
    global _model
    with _model_lock:
        if _model is None:
            # Imported here so just importing this file stays instant.
            from fastembed import TextEmbedding

            EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            _model = TextEmbedding(
                model_name=EMBED_MODEL,
                cache_dir=str(EMBED_CACHE_DIR),
                threads=1,  # one thread keeps memory and CPU use low
            )
        return _model


def _normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1. After this, a plain dot product between
    two vectors equals their cosine similarity (1.0 means the same meaning)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of document chunks. Returns one row per text."""
    model = _get_model()
    # batch_size=16 keeps the memory peak small on a tiny server.
    vectors = np.array(list(model.embed(texts, batch_size=16)), dtype=np.float32)
    return _normalise(vectors)


def embed_query(question: str) -> np.ndarray:
    """Embed the user's question. BGE models work best when questions are
    embedded with their special query prefix, which query_embed adds."""
    model = _get_model()
    embed_fn = getattr(model, "query_embed", model.embed)
    vectors = np.array(list(embed_fn([question])), dtype=np.float32)
    return _normalise(vectors)[0]


def warm_up() -> None:
    """Load the model and run one tiny example, so the first real request is fast."""
    embed_texts(["warm up"])


if __name__ == "__main__":
    # `python -m src.embeddings` downloads the model ahead of time.
    warm_up()
    print("Embedding model is ready.")
