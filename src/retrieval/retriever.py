from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import TOP_K_RETRIEVAL, TOP_K_FINAL


# ── Cross-encoder re-ranker ───────────────────────────────────────────────────
# We load this once at module level so it isn't reloaded on every query.
# This model is ~90MB and downloads automatically on first use.
print("  Loading re-ranker model...")
RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", local_files_only=True)
print("  Re-ranker loaded.")


def semantic_search(
    vectorstore: Chroma,
    query: str,
    k: int = TOP_K_RETRIEVAL
) -> list[Document]:
    """
    Searches the vector store using semantic similarity.

    The query is embedded into a vector, then ChromaDB finds the k
    chunks whose vectors are closest (most similar in meaning).
    This catches results even when the exact words don't match.
    """
    results = vectorstore.similarity_search(query, k=k)
    return results


def bm25_search(
    all_chunks: list[Document],
    query: str,
    k: int = TOP_K_RETRIEVAL
) -> list[Document]:
    """
    Searches chunks using BM25 — a classical keyword ranking algorithm.

    How BM25 works:
    ────────────────
    BM25 scores each chunk based on:
    - Term frequency: how often query words appear in the chunk
    - Inverse document frequency: rare words score higher than common ones
    - Document length normalization: long chunks aren't unfairly rewarded

    Why use BM25 alongside semantic search?
    ─────────────────────────────────────────
    Semantic search is great for meaning but can miss exact matches.
    If a user asks "What is the fee for CS program 2022?", semantic
    search might retrieve chunks about admission generally.
    BM25 will directly find chunks containing "fee", "CS", "2022".

    Combining both = Hybrid Retrieval. Industry standard.
    """
    # Tokenize all chunks into word lists for BM25
    tokenized_chunks = [
        chunk.page_content.lower().split()
        for chunk in all_chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Get indices of top k scores, sorted descending
    top_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    return [all_chunks[i] for i in top_indices]


def hybrid_search(
    vectorstore: Chroma,
    all_chunks: list[Document],
    query: str,
    k: int = TOP_K_RETRIEVAL
) -> list[Document]:
    """
    Combines semantic search and BM25 keyword search.

    Strategy:
    - Run both searches independently
    - Merge results, removing duplicates (by content hash)
    - Return the combined unique set for re-ranking

    This gives us broad coverage — semantic search catches
    meaning-based matches, BM25 catches exact keyword matches.
    """
    semantic_results = semantic_search(vectorstore, query, k=k)
    bm25_results     = bm25_search(all_chunks, query, k=k)

    # Deduplicate by page content
    seen    = set()
    merged  = []

    for doc in semantic_results + bm25_results:
        content_hash = hash(doc.page_content)
        if content_hash not in seen:
            seen.add(content_hash)
            merged.append(doc)

    print(f"  Hybrid search: {len(semantic_results)} semantic "
          f"+ {len(bm25_results)} BM25 "
          f"= {len(merged)} unique candidates")

    return merged


def rerank(
    query: str,
    candidates: list[Document],
    top_k: int = TOP_K_FINAL
) -> list[Document]:
    """
    Re-ranks candidate chunks using a CrossEncoder model.

    Why re-rank?
    ─────────────
    Both semantic search and BM25 use fast "bi-encoder" approaches —
    they embed the query and chunks SEPARATELY, then compare vectors.
    This is fast but imprecise.

    A CrossEncoder takes the query AND a chunk TOGETHER as input
    and scores how well the chunk actually answers the query.
    It's much more accurate because it sees both at the same time.

    The trade-off: CrossEncoders are too slow to run on 10,000 chunks.
    So we use the fast methods first to get ~20 candidates,
    then use the CrossEncoder to precisely re-rank just those 20.

    This two-stage approach is the industry standard pattern.
    """
    if not candidates:
        return []

    # Create (query, chunk_text) pairs for the CrossEncoder
    pairs = [(query, doc.page_content) for doc in candidates]

    # Score each pair — higher score = more relevant
    scores = RERANKER.predict(pairs)

    # Sort candidates by score descending
    scored = sorted(
        zip(scores, candidates),
        key=lambda x: x[0],
        reverse=True
    )

    top_docs = [doc for _, doc in scored[:top_k]]

    print(f"  Re-ranking: {len(candidates)} candidates -> top {len(top_docs)} chunks")
    return top_docs


def retrieve(
    query: str,
    vectorstore: Chroma,
    all_chunks: list[Document],
) -> list[Document]:
    """
    Master retrieval function — runs the full pipeline:
    1. Hybrid search (semantic + BM25)
    2. Re-ranking with CrossEncoder
    3. Returns the final top chunks ready for the LLM

    This is the only function the rest of the app needs to call.
    """
    print(f"\nRetrieving for: '{query}'")

    candidates = hybrid_search(vectorstore, all_chunks, query)
    final_docs  = rerank(query, candidates)

    return final_docs