# Multimodal RAG Assistant (lightweight)
https://multimodal-rag-qtwr.onrender.com

Upload a PDF, ask questions, and get answers that cite the page they came
from, together with the images from those pages. Built to run on a free
512 MB server.

## How it works

1. **Ingest** (`src/ingest.py`): PyMuPDF reads each page. The text is cut into
   overlapping chunks with LangChain's text splitter. Useful images (not tiny
   icons, not a logo repeated on every page) are saved to disk.
2. **Embed** (`src/embeddings.py`): every chunk becomes a vector using the
   open-source BGE model, run through ONNX instead of PyTorch.
3. **Store** (`src/vectorstore.py`): vectors sit in one numpy matrix saved to
   `vectorstore/`. Searching is a dot product (cosine similarity).
4. **Retrieve** (`src/retriever.py`): the question is embedded and the closest
   chunks are found. Images from those same pages come along.
5. **Generate** (`src/generator.py`): the chunks go to an LLM (Groq by default)
   with the instruction "answer only from this context and cite [Page N]".
6. **Serve** (`app/api.py` + `static/index.html`): FastAPI with a small web page.

## What changed from the first version

| First version | This version | Why |
|---|---|---|
| CLIP + PyTorch for everything | BGE text model on ONNX | PyTorch alone filled Render's 512 MB |
| Text and images both embedded | Only text embedded; images shown from cited pages | No image model to load |
| Chroma database | numpy matrix saved to disk | Chroma uses a lot of memory when it loads |
| Re-uploading added duplicates | Re-uploading replaces the old copy | Fixed the stale-index problem |
| Crashes returned an empty reply | Every reply is JSON, with a readable error | Fixed "Unexpected end of JSON input" |

## Run it on your computer

Use Python 3.11 or 3.12 if you can (some packages lag behind the newest Python).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env       # then open .env and paste your Groq key
python -m uvicorn app.api:app --reload
```

Open http://127.0.0.1:8000, upload a short PDF (about 10 pages to start), ask a
question. The first run downloads the embedding model (about 100 MB).

From the command line instead:

```powershell
python -m src.pipeline path\to\file.pdf
python -m src.pipeline "What is this document about?"
```

## Tests

```powershell
pip install -r requirements-dev.txt
pytest tests/ -v
```

The tests use a tiny fake embedder, so they need no model, PDF or API key.

## Deploy on Render (free plan)

Push this folder to GitHub, then on Render create a **Web Service** from the repo.

- **Docker runtime (recommended):** Render finds the `Dockerfile`. The embedding
  model is downloaded while building, so the first upload is faster.
- **Python runtime:** Build command `pip install -r requirements.txt`,
  start command `uvicorn app.api:app --host 0.0.0.0 --port $PORT`.

Add these under **Environment**:

| Name | Value |
|---|---|
| `OPENAI_API_KEY` | your Groq key |
| `OPENAI_BASE_URL` | `https://api.groq.com/openai/v1` |
| `GENERATION_MODEL` | `llama-3.3-70b-versatile` |

Free-plan facts to plan around:

- The server sleeps after 15 minutes idle, so the first visit takes about a minute.
- The disk is wiped on every restart, so the index disappears. Visitors upload a PDF each time.
- Everyone shares one index. That is fine for a demo, not for private documents.
- PDFs are limited to 25 pages and 20 MB (`MAX_PAGES`, `MAX_UPLOAD_MB`).
- Scanned PDFs (pictures of text) have no text to read, so they are rejected.

## Using your own front end

The API is the same as before, so an existing page keeps working:

- `POST /ingest` with a PDF in a form field named `file`
- `POST /ask` with `{"question": "..."}`, which returns `answer`, `sources` and `images`

## What has and has not been tested

The logic is covered by `tests/test_core.py` (chunking, storing, searching, citing,
error handling) and passes. The pieces that need the real PyMuPDF, the BGE model,
and a live LLM key were not run together when this was written, so treat your
first real upload as the first full test. If something breaks, the error message
on the page and the Render logs will say where.

## Describing this project honestly on a resume

Say what the code does. For example:

- Built a RAG pipeline in Python and FastAPI that answers questions about PDFs
  with page-level citations, using LangChain text splitters, ONNX-based BGE
  embeddings and cosine-similarity search.
- Surfaces the images from the cited pages next to each answer.
- Fit the app into a 512 MB free host by replacing PyTorch with ONNX embeddings
  and a numpy vector index, and added upload limits and JSON error handling.

LangChain is only used for text splitting here, and images are shown by page
rather than embedded, so word those parts accordingly.
