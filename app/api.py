"""
The web layer. It stays thin on purpose: check the request, save the upload,
then call src/pipeline.py, which does the real work.

Every reply is JSON, even errors. (The old version crashed and sent back an
empty body, which showed up in the browser as "Unexpected end of JSON input".)
"""

import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src import embeddings, pipeline, vectorstore
from src.config import IMAGES_DIR, MAX_PAGES, MAX_UPLOAD_MB, OPENAI_API_KEY, PDF_DIR, STATIC_DIR
from src.ingest import PdfTooLargeError
from src.pipeline import NoTextError

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)


def _warm_up() -> None:
    try:
        embeddings.warm_up()
    except Exception as err:  # never let a failed warm-up stop the server starting
        print(f"[warn] embedding warm-up failed: {err}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model in the background: the server starts answering
    # health checks straight away, and the first upload is not slow.
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(
    title="Multimodal RAG Assistant",
    description="Ask questions about a PDF and get page-cited answers with the page's images.",
    version="2.0.0",
    lifespan=lifespan,
)

# Extracted images are served from here, e.g. /images/report/p3_img0.png
app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


@app.exception_handler(Exception)
async def unexpected_error(request, exc):
    # Anything we did not expect still gets a proper JSON reply.
    return JSONResponse(status_code=500, content={"detail": f"Unexpected server error ({type(exc).__name__})."})


def _safe_filename(name: str) -> str:
    """Keep only letters, digits, dot, dash and underscore."""
    name = name.replace("\\", "/").split("/")[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


@app.get("/")
def home():
    page = STATIC_DIR / "index.html"
    if page.exists():
        return FileResponse(page)
    return {"message": "Multimodal RAG Assistant is running. Visit /docs for the API."}


@app.get("/health")
def health():
    return {"status": "ok", **vectorstore.stats(), "max_pages": MAX_PAGES,
            "llm_configured": bool(OPENAI_API_KEY)}


@app.post("/ingest")
def ingest(file: UploadFile):
    """Save the uploaded PDF, index it, and report what was found.

    This is a plain `def` (not async) so FastAPI runs it in a worker thread and
    the server can still answer /health while a PDF is being indexed.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    filename = _safe_filename(file.filename)
    if Path(filename).stem in ("", "."):
        filename = "document.pdf"
    save_path = PDF_DIR / filename

    # Copy the upload to disk in 1 MB pieces so a big file never sits in memory.
    limit = MAX_UPLOAD_MB * 1024 * 1024
    size, too_big = 0, False
    with open(save_path, "wb") as out:
        while True:
            block = file.file.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > limit:
                too_big = True
                break
            out.write(block)
    if too_big:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail=f"File is larger than {MAX_UPLOAD_MB} MB.")

    try:
        result = pipeline.ingest_pdf(save_path)
    except PdfTooLargeError as err:
        raise HTTPException(status_code=413, detail=str(err))
    except NoTextError as err:
        raise HTTPException(status_code=422, detail=str(err))
    finally:
        # The PDF itself is not needed once its text and images are extracted.
        save_path.unlink(missing_ok=True)

    return {
        "filename": filename,
        "text_chunks_indexed": result["chunks"],
        "images_indexed": result["images"],
        "message": f"Indexed {result['chunks']} text chunks and {result['images']} images.",
    }


class AskRequest(BaseModel):
    question: str


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please type a question.")
    return pipeline.ask(question)
