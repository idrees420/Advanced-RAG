import time
import os
import sys

# Configure stdout to handle unicode characters like '\u2192' to avoid UnicodeEncodeError
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from src.ingestion.vectorstore import save_chunks
from main import initialize, ingest_urls
from src.llm.query_rewriter import rewrite_query, decompose_query
from src.retrieval.retriever import retrieve
from src.llm.generator import generate_answer
from web_search import search_website, answer_from_website

app = FastAPI(title="Advanced RAG API")

# Ensure public directory exists
os.makedirs("public", exist_ok=True)
app.mount("/static", StaticFiles(directory="public"), name="static")

VS = None
CHUNKS = None
LLM = None

@app.on_event("startup")
def startup_event():
    global VS, CHUNKS, LLM
    print("Initializing RAG system via API...")
    VS, CHUNKS, LLM = initialize()
    print("RAG system initialized and ready!")

class ChatRequest(BaseModel):
    query: str

class AddUrlRequest(BaseModel):
    url: str

@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    user_input = req.query.strip()
    if not user_input:
        return {"answer": "Please ask a question.", "sources": ""}

    try:
        rewritten = rewrite_query(user_input, LLM)
        time.sleep(2)

        sub_queries = decompose_query(rewritten, LLM)
        time.sleep(2)

        all_retrieved = []
        seen_hashes   = set()

        for sub_query in sub_queries:
            results = retrieve(sub_query, VS, CHUNKS)
            for doc in results:
                h = hash(doc.page_content)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    all_retrieved.append(doc)

        needs_fallback = False
        final_answer = ""
        sources = ""

        if not all_retrieved:
            needs_fallback = True
        else:
            result = generate_answer(user_input, all_retrieved, LLM)
            final_answer = result.get("answer", "")
            if "I don't have enough information" in final_answer:
                needs_fallback = True
            else:
                sources = result.get("sources", "")

        if needs_fallback:
            context = search_website(user_input, base_url="https://www.uetmardan.edu.pk/")
            if context.strip():
                final_answer = answer_from_website(user_input, context, LLM)
                sources = "  - https://www.uetmardan.edu.pk/"
            else:
                final_answer = "Sorry, I could not find this information in the local documents or the university website."
                sources = ""

        return {
            "answer": final_answer,
            "sources": sources
        }

    except Exception as e:
        return {"error": str(e)}

@app.post("/api/add-url")
def add_url_endpoint(req: AddUrlRequest):
    global CHUNKS, VS
    url = req.url.strip()
    if not url:
        return {"error": "Please provide a URL."}
    if "uetmardan.edu.pk" not in url.lower():
        return {"error": "Only UET Mardan URLs are allowed."}

    CHUNKS, VS = ingest_urls([url], CHUNKS, VS)
    save_chunks(CHUNKS)
    return {"message": f"Successfully ingested {url}"}

@app.get("/")
def serve_frontend():
    with open("public/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
