"""
Tests for the parts of the project that do not need a real PDF, embedding
model or language model. A tiny fake embedder stands in for the real one, so
these run in a second and prove the wiring (chunking, storing, searching,
citing) is correct.

Run with:  pytest tests/ -v      (or: python -m tests.test_core)
"""

import re
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src import config, generator, pipeline, retriever, vectorstore  # noqa: E402
from src.ingest import Chunk, ImageRef, _fallback_split, split_text  # noqa: E402


# --- helpers -------------------------------------------------------------------

@contextmanager
def isolated_index():
    """Point the vector store at a throwaway folder for the length of one test."""
    with tempfile.TemporaryDirectory() as tmp:
        old = config.INDEX_DIR
        config.INDEX_DIR = Path(tmp)
        vectorstore.reset_memory()
        try:
            yield
        finally:
            config.INDEX_DIR = old
            vectorstore.reset_memory()


def fake_embed(texts):
    """A word-counting stand-in for the real model: texts that share words get
    similar vectors, which is all the tests need."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, hash(word) % 64] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return out / norms


# --- chunking ------------------------------------------------------------------

LONG_TEXT = " ".join(f"word{i}" for i in range(600))


def test_split_text_never_cuts_a_word():
    chunks = split_text(LONG_TEXT, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    original_words = set(LONG_TEXT.split())
    for chunk in chunks:
        assert len(chunk) <= 200
        assert set(chunk.split()) <= original_words


def test_fallback_split_overlaps_and_ends():
    chunks = _fallback_split(LONG_TEXT, 200, 40)
    assert chunks[0].split()[-1] in chunks[1].split()   # neighbouring chunks share words
    assert chunks[-1].split()[-1] == "word599"            # nothing lost at the end


def test_split_text_handles_empty_and_short():
    assert split_text("   \n  ") == []
    assert split_text("short page") == ["short page"]


# --- vector store ----------------------------------------------------------------

def _chunk(source, page, text):
    return {"chunk_id": f"{source}_{page}", "source": source, "page": page, "text": text}


def test_search_returns_best_match_first():
    with isolated_index():
        texts = ["power bi dashboards and reports", "cooking pasta with tomato sauce"]
        chunks = [_chunk("a", 1, texts[0]), _chunk("a", 2, texts[1])]
        vectorstore.add_document("a", chunks, fake_embed(texts), [])
        hits = vectorstore.search(fake_embed(["what are dashboards"])[0], 2)
        assert hits[0]["page"] == 1


def test_reuploading_same_source_replaces_it():
    with isolated_index():
        for _ in range(2):
            texts = ["alpha beta"]
            vectorstore.add_document("doc", [_chunk("doc", 1, texts[0])], fake_embed(texts), [])
        assert vectorstore.stats()["chunks"] == 1


def test_index_survives_a_restart():
    with isolated_index():
        texts = ["persistent text about sales"]
        vectorstore.add_document("doc", [_chunk("doc", 4, texts[0])], fake_embed(texts), [])
        vectorstore.reset_memory()  # simulates restarting the server
        hits = vectorstore.search(fake_embed(["sales"])[0], 1)
        assert hits and hits[0]["page"] == 4


def test_images_come_from_the_cited_pages():
    with isolated_index():
        texts = ["page one text", "page two text"]
        chunks = [_chunk("doc", 1, texts[0]), _chunk("doc", 2, texts[1])]
        images = [
            {"source": "doc", "page": 2, "path": "doc/p2_img0.png"},
            {"source": "doc", "page": 9, "path": "doc/p9_img0.png"},
        ]
        vectorstore.add_document("doc", chunks, fake_embed(texts), images)
        hits = [dict(chunks[1], score=1.0)]
        shown = vectorstore.images_for_hits(hits, 4)
        assert [i["path"] for i in shown] == ["doc/p2_img0.png"]


# --- full pipeline with fakes --------------------------------------------------------

def test_ingest_then_ask_end_to_end():
    with isolated_index():
        texts = ["power bi is a business analytics tool", "bananas are yellow fruit"]
        fake_chunks = [Chunk("r_p1_c0", "report", 1, texts[0]), Chunk("r_p2_c0", "report", 2, texts[1])]
        fake_images = [ImageRef("report", 1, "report/p1_img0.png")]

        originals = (pipeline.extract_pdf, pipeline.embed_texts, retriever.embed_query, pipeline.generate_answer)
        pipeline.extract_pdf = lambda path: (fake_chunks, fake_images)
        pipeline.embed_texts = fake_embed
        retriever.embed_query = lambda q: fake_embed([q])[0]
        pipeline.generate_answer = lambda q, hits: "Power BI is an analytics tool [Page 1]."
        try:
            info = pipeline.ingest_pdf(Path("whatever/report.pdf"))
            assert info == {"source": "report", "chunks": 2, "images": 1}

            result = pipeline.ask("what is power bi")
            assert "Page 1" in result["answer"]
            assert result["sources"][0] == {"source": "report", "page": 1, "type": "text"}
            assert result["images"][0]["url"] == "/images/report/p1_img0.png"
        finally:
            pipeline.extract_pdf, pipeline.embed_texts, retriever.embed_query, pipeline.generate_answer = originals


def test_ask_on_empty_index_asks_for_upload():
    with isolated_index():
        result = pipeline.ask("anything")
        assert "Upload a PDF" in result["answer"] and result["sources"] == []


def test_llm_failure_still_returns_passages():
    with isolated_index():
        texts = ["some useful passage about charts"]
        vectorstore.add_document("doc", [_chunk("doc", 3, texts[0])], fake_embed(texts), [])

        def broken(q, hits):
            raise generator.LLMError("The language model provider says your credits have run out.")

        originals = (retriever.embed_query, pipeline.generate_answer)
        retriever.embed_query = lambda q: fake_embed([q])[0]
        pipeline.generate_answer = broken
        try:
            result = pipeline.ask("charts")
            assert "credits have run out" in result["answer"]
            assert "some useful passage" in result["answer"]
        finally:
            retriever.embed_query, pipeline.generate_answer = originals


# --- language model errors ------------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def test_friendly_error_messages():
    original_post, original_key = generator.requests.post, generator.OPENAI_API_KEY
    generator.OPENAI_API_KEY = "test-key"
    try:
        for code, phrase in [(401, "API key"), (402, "credits"), (404, "not found"), (429, "rate limited")]:
            generator.requests.post = lambda *a, _c=code, **k: FakeResponse(_c)
            try:
                generator.generate_answer("q", [])
                raise AssertionError("expected LLMError")
            except generator.LLMError as err:
                assert phrase in str(err)
    finally:
        generator.requests.post, generator.OPENAI_API_KEY = original_post, original_key


def test_successful_llm_reply_is_returned():
    original_post, original_key = generator.requests.post, generator.OPENAI_API_KEY
    generator.OPENAI_API_KEY = "test-key"
    generator.requests.post = lambda *a, **k: FakeResponse(200, {"choices": [{"message": {"content": " Hi [Page 2] "}}]})
    try:
        assert generator.generate_answer("q", [_chunk("d", 2, "text")]) == "Hi [Page 2]"
    finally:
        generator.requests.post, generator.OPENAI_API_KEY = original_post, original_key


if __name__ == "__main__":
    # Lets you run the tests with plain Python, without pytest installed.
    names = [n for n in dir(sys.modules[__name__]) if n.startswith("test_")]
    for name in names:
        globals()[name]()
        print("PASS", name)
    print(f"\nAll {len(names)} tests passed.")
