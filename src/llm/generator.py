from langchain_mistralai import ChatMistralAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from src.config import MISTRAL_API_KEY, MISTRAL_MODEL


def get_llm() -> ChatMistralAI:
    """
    Initializes the Mistral LLM client.
    We load this once and reuse it across queries.
    """
    return ChatMistralAI(
        api_key=MISTRAL_API_KEY,
        model=MISTRAL_MODEL,
        temperature=0.1,  # Low temperature = focused, factual answers
    )


def format_context(chunks: list[Document]) -> str:
    """
    Formats retrieved chunks into a clean context string for the LLM.

    Each chunk is numbered and includes its source so the LLM
    can cite where the information came from.

    What is a context window?
    ──────────────────────────
    The LLM can only read a fixed amount of text at once — its
    "context window". By formatting only our top 4 re-ranked chunks
    here, we give the LLM focused, relevant information instead of
    dumping the entire document into it.
    """
    context_parts = []

    for i, chunk in enumerate(chunks, 1):
        source = chunk.metadata.get("source", "Unknown")
        page   = chunk.metadata.get("page", "N/A")

        context_parts.append(
            f"[Source {i}] File: {source} | Page: {page}\n"
            f"{chunk.page_content}"
        )

    return "\n\n---\n\n".join(context_parts)


def format_sources(chunks: list[Document]) -> str:
    """
    Builds a clean sources list to append at the end of the answer.
    This makes the RAG system transparent — users can verify answers.
    """
    sources = []
    seen    = set()

    for chunk in chunks:
        source = chunk.metadata.get("source", "Unknown")
        page   = chunk.metadata.get("page", "N/A")
        doc_type = chunk.metadata.get("type", "document")

        key = f"{source}_{page}"
        if key not in seen:
            seen.add(key)
            if doc_type == "website":
                sources.append(f"  - {source}")
            else:
                sources.append(f"  - {source} (page {page})")

    return "\n".join(sources)


def generate_answer(
    query: str,
    chunks: list[Document],
    llm: ChatMistralAI = None,
) -> dict:
    """
    The final step of the RAG pipeline.

    Takes the user's question and the retrieved chunks,
    formats them into a prompt, sends to Mistral, and returns
    both the answer and the sources it came from.

    How RAG prompting works:
    ─────────────────────────
    We give the LLM two messages:

    1. SystemMessage — tells the LLM its role and rules:
       "You are a helpful assistant. Answer ONLY from the context
        provided. If the answer isn't there, say so."

    2. HumanMessage — contains the actual context + question:
       "Context: [chunk1] [chunk2] [chunk3] [chunk4]
        Question: What programs does UET Mardan offer?"

    The "answer only from context" instruction is critical. Without
    it, the LLM might answer from its training data instead of your
    documents — which defeats the entire purpose of RAG.
    """
    if llm is None:
        llm = get_llm()

    context = format_context(chunks)

    system_prompt = """You are an expert assistant that answers questions 
based strictly on the provided context documents.

Rules:
- Answer ONLY using information from the context provided
- If the context doesn't contain enough information, say: 
  "I don't have enough information in the provided documents to answer this."
- Be concise but complete
- When citing information, reference the source number e.g. [Source 1]
- Do not make up or infer information not present in the context"""

    human_prompt = f"""Context documents:
{context}

Question: {query}

Please answer the question based on the context above."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    print(f"\n  Sending {len(chunks)} chunks to Mistral...")
    response = llm.invoke(messages)
    answer   = response.content

    sources = format_sources(chunks)

    return {
        "question": query,
        "answer":   answer,
        "sources":  sources,
        "chunks":   chunks,
    }


def pretty_print_result(result: dict) -> None:
    """
    Prints the final answer in a clean, readable format.
    """
    print("\n" + "="*60)
    print("QUESTION:")
    print(f"  {result['question']}")
    print("\nANSWER:")
    print(f"  {result['answer']}")
    print("\nSOURCES:")
    print(result['sources'])
    print("="*60)