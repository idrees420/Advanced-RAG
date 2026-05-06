import os
from dotenv import load_dotenv

# Load the .env file so os.environ can read our API key
load_dotenv()

# ── Mistral ──────────────────────────────────────────────
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")
MISTRAL_MODEL   = "mistral-large-latest"

# ── Embedding model (free, runs locally) ─────────────────
# This model converts text into vectors (lists of numbers).
# "all-MiniLM-L6-v2" is small, fast, and very good for search tasks.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ── ChromaDB ─────────────────────────────────────────────
# This is the folder where ChromaDB will save your vectors on disk.
VECTORSTORE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "vectorstore")
COLLECTION_NAME  = "rag_documents"

# ── Chunking settings ────────────────────────────────────
# When we load a document, we split it into smaller pieces called "chunks".
# CHUNK_SIZE: how many characters each chunk can have.
# CHUNK_OVERLAP: how many characters the next chunk shares with the previous one.
# Overlap ensures that a sentence split across two chunks is never lost.
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200

# ── Retrieval settings ───────────────────────────────────
# How many chunks to retrieve from the vector store per query.
TOP_K_RETRIEVAL = 10
# After re-ranking, how many final chunks to send to the LLM.
TOP_K_FINAL     = 4

# ── Tesseract OCR path (Windows users only) ──────────────
# If you are on Mac or Linux, leave this as None.
# If you are on Windows, paste your Tesseract path here, for example:
# TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ── Sanity check ─────────────────────────────────────────
if not MISTRAL_API_KEY:
    raise ValueError("MISTRAL_API_KEY not found. Check your .env file.")