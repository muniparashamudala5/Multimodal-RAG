"""
The two things you actually do with this project:

    ingest_pdf(path)  - read a PDF, embed its text, add it to the index
    ask(question)     - find relevant chunks, then get a cited answer

The web API (app/api.py) and the command line below both call these.
"""

import sys
from dataclasses import asdict
from pathlib import Path
from urllib.parse import quote

from src import vectorstore
from src.config import PDF_DIR
from src.embeddings import embed_texts
from src.generator import LLMError, generate_answer
from src.ingest import extract_pdf
from src.retriever import retrieve


class NoTextError(ValueError):
    """The PDF has no readable text (for example, a scanned document)."""


def ingest_pdf(pdf_path: Path) -> dict:
    chunks, images = extract_pdf(pdf_path)
    if not chunks:
        raise NoTextError("No readable text found. Scanned PDFs need OCR, which this demo does not do.")

    vectors = embed_texts([c.text for c in chunks])
    vectorstore.add_document(
        source=pdf_path.stem,
        chunks=[asdict(c) for c in chunks],
        vectors=vectors,
        images=[asdict(i) for i in images],
    )
    return {"source": pdf_path.stem, "chunks": len(chunks), "images": len(images)}


def ask(question: str) -> dict:
    if vectorstore.is_empty():
        return {"answer": "No document has been indexed yet. Upload a PDF first.", "sources": [], "images": []}

    found = retrieve(question)

    try:
        answer = generate_answer(question, found.hits)
    except LLMError as err:
        # If the language model is down or out of credits, still show what the
        # search found, so the page is never just an error.
        passages = "\n\n".join(f"[Page {h['page']}] {h['text'][:300]}..." for h in found.hits[:3])
        answer = f"{err}\n\nThe most relevant passages I found:\n\n{passages}"

    # One entry per (file, page), in page order.
    pages = sorted({(h["source"], h["page"]) for h in found.hits}, key=lambda p: (p[0], p[1]))
    return {
        "answer": answer,
        "sources": [{"source": s, "page": p, "type": "text"} for s, p in pages],
        "images": [{"url": "/images/" + quote(i["path"]), "page": i["page"]} for i in found.images],
    }


def build_all() -> None:
    """Index every PDF found in data/pdfs/."""
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR}")
    for pdf in pdfs:
        print(f"Indexing {pdf.name} ...")
        print("  ->", ingest_pdf(pdf))


if __name__ == "__main__":
    # python -m src.pipeline                  index every PDF in data/pdfs/
    # python -m src.pipeline some.pdf         index one PDF
    # python -m src.pipeline "your question"  ask a question
    args = sys.argv[1:]
    if not args:
        build_all()
    elif len(args) == 1 and args[0].lower().endswith(".pdf"):
        print(ingest_pdf(Path(args[0])))
    else:
        result = ask(" ".join(args))
        print("\nAnswer:\n" + result["answer"])
        print("\nSources:", result["sources"])
