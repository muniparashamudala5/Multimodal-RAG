"""
Every setting lives in this one file, so you change a number in ONE place.

Anything that differs between your laptop and the deployed server (API keys,
size limits) comes from environment variables. Locally they are read from a
.env file; on Render you type them into the dashboard instead.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()  # does nothing if there is no .env file
except ImportError:
    pass  # python-dotenv is optional; real environment variables still work

# --- Folders -----------------------------------------------------------------
# Path(__file__) is this file (src/config.py). Going up two levels gives the
# project root, so paths work no matter where you launch Python from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PDF_DIR = PROJECT_ROOT / "data" / "pdfs"        # uploaded PDFs land here briefly
IMAGES_DIR = PROJECT_ROOT / "data" / "images"   # images pulled out of the PDFs
INDEX_DIR = PROJECT_ROOT / "vectorstore"        # the saved search index
STATIC_DIR = PROJECT_ROOT / "static"            # the web page
EMBED_CACHE_DIR = Path(os.getenv("EMBED_CACHE_DIR", PROJECT_ROOT / ".cache" / "fastembed"))

# --- Limits for a small free server --------------------------------------------
# Render's free plan has 512 MB of RAM and a very slow CPU, so we refuse
# PDFs that are too big instead of letting the server crash.
MAX_PAGES = int(os.getenv("MAX_PAGES", "25"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))

# --- Chunking ----------------------------------------------------------------
# A page of text is cut into pieces of about CHUNK_SIZE characters. Each piece
# repeats the last CHUNK_OVERLAP characters of the previous one so a sentence
# on the border is not lost.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# --- Images ------------------------------------------------------------------
MIN_IMAGE_SIDE = 120        # skip images smaller than this (icons, bullets, logos)
MAX_IMAGES_PER_PAGE = 3     # keep at most this many images from each page
MAX_IMAGES_SHOWN = 4        # show at most this many images with one answer

# --- Embeddings --------------------------------------------------------------
# A small open-source text embedding model (BGE). It runs through ONNX, which
# is far lighter than PyTorch, so it fits in a 512 MB server.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

# --- Retrieval ---------------------------------------------------------------
TOP_K = 5   # how many text chunks to hand to the language model

# --- Language model (any OpenAI-compatible API, e.g. Groq) ---------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "llama-3.3-70b-versatile")
