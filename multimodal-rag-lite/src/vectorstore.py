"""
Step 3: a deliberately tiny vector store.

All the text vectors sit in one numpy matrix (one row per chunk). To search,
we multiply that matrix by the question's vector: the rows with the biggest
scores are the chunks closest in meaning. For a few hundred chunks this is
instant, needs no database server, and uses very little memory, which is why
it is used here instead of Chroma on a 512 MB server.

Saved on disk as two files in the vectorstore/ folder:
    vectors.npy  - the matrix of embeddings
    meta.json    - the text, page and source of every row, plus image info
"""

import json
import threading

import numpy as np

from src import config

# One lock so two web requests can never change the index at the same moment.
_lock = threading.RLock()

# The index lives in memory while the server runs and is saved after each change.
_state = {"loaded": False, "vectors": None, "chunks": [], "images": []}


def _vectors_path():
    return config.INDEX_DIR / "vectors.npy"


def _meta_path():
    return config.INDEX_DIR / "meta.json"


def reset_memory() -> None:
    """Forget what is in memory (the files on disk are untouched). Tests use this."""
    with _lock:
        _state.update(loaded=False, vectors=None, chunks=[], images=[])


def _load_from_disk() -> None:
    # Called while holding the lock. Reads the saved index the first time only.
    if _state["loaded"]:
        return
    _state["loaded"] = True
    if _vectors_path().exists() and _meta_path().exists():
        _state["vectors"] = np.load(_vectors_path())
        meta = json.loads(_meta_path().read_text(encoding="utf-8"))
        _state["chunks"] = meta["chunks"]
        _state["images"] = meta["images"]


def _save_to_disk() -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    if _state["vectors"] is None:  # nothing left, so remove the saved files
        _vectors_path().unlink(missing_ok=True)
        _meta_path().unlink(missing_ok=True)
        return
    np.save(_vectors_path(), _state["vectors"])
    meta = {"chunks": _state["chunks"], "images": _state["images"]}
    _meta_path().write_text(json.dumps(meta), encoding="utf-8")


def _remove_source(source: str) -> None:
    # Called while holding the lock. Drops every row that came from `source`.
    if _state["vectors"] is None:
        return
    keep = [i for i, c in enumerate(_state["chunks"]) if c["source"] != source]
    _state["chunks"] = [_state["chunks"][i] for i in keep]
    _state["images"] = [im for im in _state["images"] if im["source"] != source]
    _state["vectors"] = _state["vectors"][keep] if keep else None


def add_document(source: str, chunks: list[dict], vectors, images: list[dict]) -> None:
    """Add one PDF to the index. If a PDF with the same name was added before,
    its old rows are replaced, so re-uploading never creates duplicates."""
    with _lock:
        _load_from_disk()
        _remove_source(source)
        vectors = np.asarray(vectors, dtype=np.float32)
        if _state["vectors"] is None:
            _state["vectors"] = vectors
        else:
            _state["vectors"] = np.vstack([_state["vectors"], vectors])
        _state["chunks"].extend(chunks)
        _state["images"].extend(images)
        _save_to_disk()


def search(query_vector, top_k: int) -> list[dict]:
    """Return the top_k chunks closest to the question, best first."""
    with _lock:
        _load_from_disk()
        if _state["vectors"] is None or not _state["chunks"]:
            return []
        scores = _state["vectors"] @ query_vector  # cosine similarity for every chunk
        best = np.argsort(-scores)[: min(top_k, len(scores))]
        return [dict(_state["chunks"][i], score=float(scores[i])) for i in best]


def images_for_hits(hits: list[dict], limit: int) -> list[dict]:
    """Pick images from the same pages as the best text hits (best page first)."""
    with _lock:
        _load_from_disk()
        picked, seen = [], set()
        for hit in hits:
            for image in _state["images"]:
                same_page = image["source"] == hit["source"] and image["page"] == hit["page"]
                if same_page and image["path"] not in seen:
                    picked.append(image)
                    seen.add(image["path"])
                    if len(picked) >= limit:
                        return picked
        return picked


def is_empty() -> bool:
    with _lock:
        _load_from_disk()
        return not _state["chunks"]


def stats() -> dict:
    with _lock:
        _load_from_disk()
        return {
            "documents": sorted({c["source"] for c in _state["chunks"]}),
            "chunks": len(_state["chunks"]),
            "images": len(_state["images"]),
        }
