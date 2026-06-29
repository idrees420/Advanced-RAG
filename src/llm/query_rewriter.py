from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm.generator import get_llm


def rewrite_query(query: str, llm: ChatMistralAI = None) -> str:
    """
    Rewrites a user's query to be more effective for retrieval.

    Why rewrite queries?
    ─────────────────────
    Users type questions the way they think, not the way documents
    are written. For example:

      User types  : "fees?"
      Document has: "The annual tuition fee for BS programs is Rs. 45,000"

    The word "fees" might not semantically match "tuition fee" strongly
    enough. A rewritten query like "What is the tuition fee structure
    for undergraduate programs?" will retrieve far better chunks.

    Real-world query problems this solves:
    - Too short    : "fees?" → expanded to full question
    - Too vague    : "tell me about it" → needs context
    - Typos        : "progarms" → "programs"
    - Conversational: "what about the hostel?" → standalone question
    - Multi-part   : splits into focused sub-questions
    """
    if llm is None:
        llm = get_llm()

    system_prompt = """You are a query optimization expert for a RAG 
(Retrieval Augmented Generation) system built for UET Mardan (University of Engineering and Technology Mardan).

Your job is to rewrite user queries to maximize retrieval effectiveness.

Rules:
- Make the query specific and detailed, keeping in mind the context is UET Mardan.
- DO NOT assume US political context (e.g., House of Representatives) for words like "house". It likely means university housing, faculty housing, or university departments.
- Use terminology likely found in formal university documents
- Fix typos and grammar
- If the query is already clear and specific, return it as-is
- Return ONLY the rewritten query, nothing else
- No explanations, no preamble, just the rewritten query"""

    human_prompt = f"""Rewrite this query for better document retrieval:

Original query: {query}

Rewritten query:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response = llm.invoke(messages)
    rewritten = response.content.strip()

    if rewritten != query:
        print(f"  Query rewritten: '{query}' -> '{rewritten}'")

    return rewritten


def decompose_query(query: str, llm: ChatMistralAI = None) -> list[str]:
    """
    Breaks a complex multi-part query into focused sub-queries.

    Why decompose?
    ───────────────
    Consider: "What are the admission requirements and fee structure
               and hostel facilities at UET Mardan?"

    This is actually THREE questions. If we search for all three at
    once, the retrieval gets diluted — we get chunks that partially
    match all three but fully answer none.

    By decomposing into:
      1. "What are the admission requirements at UET Mardan?"
      2. "What is the fee structure at UET Mardan?"
      3. "What are the hostel facilities at UET Mardan?"

    ...we run three focused retrievals and combine the results.
    This is called Query Decomposition and it dramatically improves
    answers to complex questions.
    """
    if llm is None:
        llm = get_llm()

    system_prompt = """You are a query decomposition expert for a UET Mardan university system.

Break complex queries into simple, focused sub-queries.
Each sub-query should be answerable independently.
Keep in mind that terms like "house" refer to university contexts (e.g. housing, hostels) and not political contexts.

Rules:
- If the query is simple (one topic), return it as a single item
- If complex (multiple topics), split into 2-4 focused sub-queries
- Each sub-query must be a complete, standalone question
- Return ONLY the sub-queries, one per line
- No numbering, no bullets, no explanations"""

    human_prompt = f"""Decompose this query into focused sub-queries:

Query: {query}

Sub-queries:"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response   = llm.invoke(messages)
    sub_queries = [
        line.strip()
        for line in response.content.strip().split("\n")
        if line.strip()
    ]

    if len(sub_queries) > 1:
        print(f"  Query decomposed into {len(sub_queries)} sub-queries:")
        for i, q in enumerate(sub_queries, 1):
            print(f"    {i}. {q}")

    return sub_queries