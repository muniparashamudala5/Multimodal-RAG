"""
Step 1: turn a PDF into
  (a) text chunks we can search, and
  (b) the images worth showing next to an answer.

Every chunk and every image remembers which page it came from. That page
number is what lets the final answer say "[Page 12]".
"""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    IMAGES_DIR,
    MAX_IMAGES_PER_PAGE,
    MAX_PAGES,
    MIN_IMAGE_SIDE,
)

# Browsers can only display these formats, so we skip anything else.
BROWSER_IMAGE_TYPES = {"png", "jpg", "jpeg", "gif", "webp"}


@dataclass
class Chunk:
    chunk_id: str   # unique id such as "report_p3_c0"
    source: str     # the PDF name without ".pdf"
    page: int       # page number as a human counts it (starts at 1)
    text: str


@dataclass
class ImageRef:
    source: str
    page: int
    path: str       # path inside the images folder, e.g. "report/p3_img0.png"


class PdfTooLargeError(ValueError):
    """The PDF has more pages than the demo allows."""


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Cut one page of text into overlapping chunks that never break a word."""
    # PDFs are full of line breaks in the middle of sentences. Turning every
    # run of whitespace into a single space gives clean, searchable text.
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    try:
        # LangChain's splitter is the standard tool for this job.
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        # Same idea written by hand, so the project still works without it.
        return _fallback_split(text, chunk_size, overlap)

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)


def _fallback_split(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Step back to the last space so we do not cut a word in half.
            last_space = text.rfind(" ", start, end)
            if last_space > start:
                end = last_space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        # The next chunk starts a little before this one ended (the overlap),
        # moved forward to the start of a word. max(...) guarantees we always
        # move forward, so the loop can never get stuck.
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        if space != -1:
            next_start = space + 1
        start = next_start
    return chunks


def extract_pdf(pdf_path: Path, max_pages: int = MAX_PAGES) -> tuple[list[Chunk], list[ImageRef]]:
    """Read one PDF and return its text chunks and its useful images."""
    # Imported here so the rest of the project (and the tests) work even on a
    # machine where PyMuPDF is not installed yet.
    import fitz  # "fitz" is the import name of PyMuPDF

    source = pdf_path.stem
    chunks: list[Chunk] = []
    images: list[ImageRef] = []

    pdf = fitz.open(pdf_path)
    try:
        if len(pdf) > max_pages:
            raise PdfTooLargeError(
                f"This PDF has {len(pdf)} pages. The free demo is limited to {max_pages} pages."
            )

        # Start from a clean image folder so re-uploading a PDF never leaves
        # old images behind.
        out_dir = IMAGES_DIR / source
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        seen_xrefs = set()  # an image's internal id; stops a logo repeating on every page

        for page_index in range(len(pdf)):
            page = pdf[page_index]
            page_number = page_index + 1

            # --- text ---
            for i, piece in enumerate(split_text(page.get_text())):
                chunks.append(Chunk(f"{source}_p{page_number}_c{i}", source, page_number, piece))

            # --- images ---
            saved = 0
            for img in page.get_images(full=True):
                if saved >= MAX_IMAGES_PER_PAGE:
                    break
                xref = img[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                info = pdf.extract_image(xref)
                if not info:
                    continue
                if min(info["width"], info["height"]) < MIN_IMAGE_SIDE:
                    continue  # too small to be a chart or photo
                if info["ext"].lower() not in BROWSER_IMAGE_TYPES:
                    continue

                filename = f"p{page_number}_img{saved}.{info['ext']}"
                (out_dir / filename).write_bytes(info["image"])
                images.append(ImageRef(source, page_number, f"{source}/{filename}"))
                saved += 1
    finally:
        pdf.close()

    return chunks, images
