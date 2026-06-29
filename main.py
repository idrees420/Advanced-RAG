import os
import sys

# Configure stdout to handle unicode characters like '\u2192' to avoid UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# [Antigravity]: Hello from the AI! I can edit your files directly. :)
from src.config import VECTORSTORE_PATH
from src.ingestion.loader import load_directory
from src.ingestion.chunker import chunk_documents
from src.ingestion.vectorstore import (
    build_vectorstore,
    load_vectorstore,
    vectorstore_exists,
    save_chunks,
    load_chunks,
)
from src.ingestion.scraper import scrape_multiple_urls
from src.retrieval.retriever import retrieve
from src.llm.generator import get_llm, generate_answer, pretty_print_result
from src.llm.query_rewriter import rewrite_query, decompose_query


# ── Constants ─────────────────────────────────────────────────────────────────
DOCUMENTS_DIR = "data/documents"
BANNER = """
======================================================
            Advanced RAG Application                   
      Powered by Mistral AI + ChromaDB + LangChain     
======================================================
"""


def load_all_chunks() -> list:
    """
    Loads and chunks all documents from the documents directory.
    We need the raw chunks in memory for BM25 keyword search.
    """
    docs   = load_directory(DOCUMENTS_DIR)
    chunks = chunk_documents(docs)
    return chunks


def initialize(force_rebuild: bool = False):
    """
    Initializes the RAG system.

    Smart initialization logic:
    ────────────────────────────
    - If a vector store already exists on disk → load it (fast, seconds)
    - If no vector store exists → build it from scratch (slow, minutes)
    - If force_rebuild=True → always rebuild even if one exists

    This means after the first run, startup is nearly instant because
    we never re-embed documents unless you explicitly ask for it.
    """
    print(BANNER)

    if force_rebuild or not vectorstore_exists():
        print("\nNo vector store found or rebuild forced. Building from scratch...")
        chunks = load_all_chunks()
        save_chunks(chunks)
        vs = build_vectorstore(chunks)
    else:
        chunks = load_chunks()
        if not chunks:
            print("\nChunks cache not found. Re-parsing documents...")
            chunks = load_all_chunks()
            save_chunks(chunks)
        vs = load_vectorstore()

    llm = get_llm()
    print("\nSystem ready. Let's go!\n")

    return vs, chunks, llm


def ingest_urls(urls: list[str], chunks: list, vs):
    """
    Scrapes websites and adds them to the existing vector store.

    This shows a powerful RAG pattern — you don't need to rebuild
    the entire vector store to add new documents. You can add
    new sources incrementally at any time.
    """
    print(f"\nScraping {len(urls)} URL(s)...")
    web_docs   = scrape_multiple_urls(urls)
    web_chunks = chunk_documents(web_docs)

    if not web_chunks:
        print("No content scraped.")
        return chunks, vs

    # Add new chunks to the existing vector store
    vs.add_documents(web_chunks)
    print(f"Added {len(web_chunks)} new chunks from web sources.")

    # Also add to our in-memory chunks list for BM25
    chunks.extend(web_chunks)
    save_chunks(chunks)
    return chunks, vs


def interactive_loop(vs, chunks, llm):
    """
    The main chat loop.

    Commands the user can type:
    ─────────────────────────────
    - Any question → get an answer from your documents
    - /add-url <url> → scrape a website and add it to the knowledge base
    - /rebuild → re-ingest all documents and rebuild the vector store
    - /help → show available commands
    - /quit → exit
    """
    print("Type your question below. Type /help for commands.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        # ── Commands ──────────────────────────────────────────────
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye!")
            break

        elif user_input.lower() == "/help":
            print("""
Available commands:
  /add-url <url>   → Scrape a website and add it to the knowledge base
                     Example: /add-url https://en.wikipedia.org/wiki/Python
  /rebuild         → Re-ingest all documents and rebuild vector store
  /help            → Show this message
  /quit            → Exit the application

Or just type any question to query your documents!
            """)

        elif user_input.lower().startswith("/add-url "):
            url = user_input[9:].strip()
            if not url:
                print("Please provide a URL. Example: /add-url https://uetmardan.edu.pk/some-page")
            elif "uetmardan.edu.pk" not in url.lower():
                print("Error: For security and data integrity, you can only add URLs from the official UET Mardan website (uetmardan.edu.pk).")
            else:
                chunks, vs = ingest_urls([url], chunks, vs)

        elif user_input.lower() == "/rebuild":
            print("\nRebuilding vector store from scratch...")
            chunks = load_all_chunks()
            save_chunks(chunks)
            vs     = build_vectorstore(chunks)
            print("Rebuild complete!")

        # ── Question answering ────────────────────────────────────
        else:
            try:
                # Step 1 — Rewrite the query for better retrieval
                import time
                rewritten = rewrite_query(user_input, llm)
                time.sleep(2) # Prevent API rate limits

                # Step 2 — Decompose into sub-queries if complex
                sub_queries = decompose_query(rewritten, llm)
                time.sleep(2) # Prevent API rate limits

                # Step 3 — Retrieve chunks for each sub-query
                all_retrieved = []
                seen_hashes   = set()

                for sub_query in sub_queries:
                    results = retrieve(sub_query, vs, chunks)
                    for doc in results:
                        h = hash(doc.page_content)
                        if h not in seen_hashes:
                            seen_hashes.add(h)
                            all_retrieved.append(doc)

                needs_fallback = False

                if not all_retrieved:
                    print("No relevant documents found locally.")
                    needs_fallback = True
                else:
                    # Step 4 — Generate final answer using original question
                    result = generate_answer(user_input, all_retrieved, llm)
                    
                    if "I don't have enough information" in result.get("answer", ""):
                        print("The local documents didn't have the answer.")
                        needs_fallback = True
                    else:
                        pretty_print_result(result)

                if needs_fallback:
                    print("\n[Fallback] Initiating automatic web search on UET Mardan website...")
                    from web_search import search_website, answer_from_website
                    
                    context = search_website(user_input, base_url="https://www.uetmardan.edu.pk/")
                    if context.strip():
                        print("\n--- Answer from Fallback Web Search ---")
                        answer = answer_from_website(user_input, context, llm)
                        print("\n" + "="*60)
                        print("QUESTION:")
                        print(f"  {user_input}")
                        print("\nANSWER:")
                        print(f"  {answer}")
                        print("\nSOURCES:\n  - https://www.uetmardan.edu.pk/")
                        print("="*60)
                    else:
                        print("Sorry, I could not find this information in the prospectus or university website.")

            except Exception as e:
                print(f"\nError: {e}")
                print("Please try again.\n")


def main():
    """
    Entry point. Supports an optional --rebuild flag:
      python main.py           → normal startup
      python main.py --rebuild → force rebuild vector store
    """
    force_rebuild = "--rebuild" in sys.argv

    vs, chunks, llm = initialize(force_rebuild=force_rebuild)
    interactive_loop(vs, chunks, llm)


if __name__ == "__main__":
    main()