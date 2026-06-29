import os
import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import pickle

from src.config import (
    EMBEDDING_MODEL,
    VECTORSTORE_PATH,
    COLLECTION_NAME,
)


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Loads the HuggingFace embedding model.

    What is an embedding model?
    ────────────────────────────
    An embedding model converts text into a vector — a list of numbers
    like [0.23, -0.81, 0.44, ...] with 384 dimensions.

    The magic: text with similar *meaning* gets similar vectors,
    even if the words are completely different. For example:

      "What are admission requirements?" 
      "How do I apply to the university?"

    These two sentences have very different words but nearly identical
    vectors — so when a user asks one, we can retrieve chunks that
    answer the other. This is called semantic search and it's what
    makes RAG so powerful compared to old keyword-based search.

    We use "all-MiniLM-L6-v2" — it's small (80MB), fast, and
    surprisingly accurate for a free model.
    """
    print("  Loading embedding model (first time downloads ~80MB)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("  Embedding model loaded.")
    return embeddings


def build_vectorstore(chunks: list[Document]) -> Chroma:
    """
    Takes a list of chunks, embeds them all, and stores them in ChromaDB.

    What happens here step by step:
    1. Each chunk's text is passed through the embedding model
    2. The model returns a 384-dimensional vector for each chunk
    3. ChromaDB stores both the vector AND the original text + metadata
    4. ChromaDB saves everything to disk at VECTORSTORE_PATH

    Next time you run the app, you DON'T need to re-embed everything —
    ChromaDB loads it from disk in milliseconds.

    This step can take 1-3 minutes for large document sets because
    every chunk needs to pass through the embedding model.
    """
    print(f"\nBuilding vector store with {len(chunks)} chunks...")
    os.makedirs(VECTORSTORE_PATH, exist_ok=True)

    embeddings = get_embedding_model()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=VECTORSTORE_PATH,
    )

    print(f"  Vector store built and saved to: {VECTORSTORE_PATH}")
    print(f"  Total vectors stored: {vectorstore._collection.count()}")
    return vectorstore


def load_vectorstore() -> Chroma:
    """
    Loads an already-built vector store from disk.
    Use this after the first build — no need to re-embed every time.
    """
    print("\nLoading existing vector store from disk...")
    embeddings = get_embedding_model()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=VECTORSTORE_PATH,
    )

    count = vectorstore._collection.count()
    if count == 0:
        raise ValueError("Vector store is empty. Run build_vectorstore() first.")

    print(f"  Loaded vector store with {count} vectors.")
    return vectorstore


def vectorstore_exists() -> bool:
    """
    Checks whether a vector store has already been built on disk.
    We use this to avoid re-embedding documents on every run.
    """
    chroma_db_file = os.path.join(VECTORSTORE_PATH, "chroma.sqlite3")
    return os.path.exists(chroma_db_file)


def save_chunks(chunks: list[Document]):
    """
    Saves chunks to disk using pickle to avoid re-parsing documents.
    """
    os.makedirs(VECTORSTORE_PATH, exist_ok=True)
    chunks_path = os.path.join(VECTORSTORE_PATH, "chunks.pkl")
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)
    print(f"  Saved {len(chunks)} chunks to {chunks_path}")


def load_chunks() -> list[Document]:
    """
    Loads chunks from disk using pickle.
    """
    chunks_path = os.path.join(VECTORSTORE_PATH, "chunks.pkl")
    if not os.path.exists(chunks_path):
        return []
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)
    print(f"  Loaded {len(chunks)} chunks from {chunks_path}")
    return chunks