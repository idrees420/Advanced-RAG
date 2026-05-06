from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Splits a list of Documents into smaller chunks.

    Why do we chunk?
    ─────────────────
    LLMs have a context window limit — they can only read so much text
    at once. More importantly, if you send an entire 100-page PDF to
    the LLM for every question, it's slow and expensive.

    Instead, we:
    1. Split documents into small chunks at ingestion time
    2. Store all chunks in ChromaDB
    3. At query time, only retrieve the 4-5 most relevant chunks
    4. Send only those chunks to the LLM

    This makes the system fast, cheap, and actually more accurate —
    because the LLM gets focused, relevant context instead of noise.

    Why RecursiveCharacterTextSplitter?
    ────────────────────────────────────
    This is the smartest splitter in LangChain. It tries to split text
    in this order of preference:
      1. On paragraph breaks (\n\n)
      2. On newlines (\n)
      3. On sentences (". ")
      4. On words (" ")
      5. On characters (last resort)

    It always tries the least destructive split first, so sentences
    and paragraphs stay intact as much as possible.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,   # adds char position to metadata — useful for debugging
    )

    chunks = splitter.split_documents(documents)

    # Add a chunk index to each chunk's metadata so we can trace it back
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
        chunk.metadata["chunk_size"] = len(chunk.page_content)

    print(f"\nChunking complete:")
    print(f"  Input  : {len(documents)} document(s)")
    print(f"  Output : {len(chunks)} chunk(s)")
    print(f"  Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")

    return chunks


def inspect_chunks(chunks: list[Document], n: int = 3) -> None:
    """
    Helper function to print the first n chunks so you can
    visually verify the chunking looks correct.
    Use this during development to tune CHUNK_SIZE and CHUNK_OVERLAP.
    """
    print(f"\n── Inspecting first {n} chunks ──")
    for i, chunk in enumerate(chunks[:n]):
        print(f"\nChunk {i+1}:")
        print(f"  Source    : {chunk.metadata.get('source', 'unknown')}")
        print(f"  Page      : {chunk.metadata.get('page', 'N/A')}")
        print(f"  Size      : {chunk.metadata.get('chunk_size')} chars")
        print(f"  Content   : {chunk.page_content[:150]}...")
        print(f"  {'─'*50}")