<div align="center">
  <img src="https://img.shields.io/badge/Mistral_AI-000000?style=for-the-badge&logo=mistral&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/ChromaDB-4A90E2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white" />
  <h1>🎓 UET Mardan - Advanced RAG Assistant</h1>
  <p>A high-performance, production-ready Retrieval-Augmented Generation (RAG) Web Application built specifically for University Admissions and Prospectus querying.</p>
</div>

<hr>

## ✨ Features

- **Beautiful Web Interface:** A sleek, premium dark-mode UI with glassmorphism, smooth animations, and responsive design.
- **Lightning Fast Startup:** Documents and vectors are cached natively. No more waiting minutes for Optical Character Recognition (OCR) to run on every startup!
- **Hybrid Search (BM25 + Semantic):** Uses classical keyword search combined with modern semantic vector search for maximum retrieval accuracy.
- **Cross-Encoder Re-ranking:** Re-ranks the retrieved documents dynamically using a cross-encoder model to ensure the LLM gets only the absolute best context.
- **RESTful API Backend:** Decoupled architecture using **FastAPI** to easily serve the UI, making it ready to be integrated into any existing website.
- **Dynamic Web Ingestion:** Add new URLs to the knowledge base directly from the web interface on the fly!

## 🛠️ Technology Stack

- **Backend:** Python, FastAPI, Uvicorn
- **AI / LLM:** Mistral AI (`ChatMistralAI`), LangChain
- **Vector Database:** ChromaDB
- **Embeddings & Re-ranking:** HuggingFace (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (with marked.js)

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+
- A valid `MISTRAL_API_KEY` inside your `.env` file.

### 2. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/idrees420/Advanced-RAG.git
cd Advanced-RAG
python -m venv venv
venv\Scripts\activate  # On Windows
pip install -r requirements.txt
pip install fastapi uvicorn pydantic
```

### 3. Running the Application
Start the FastAPI server:
```bash
uvicorn app:app --reload
```
Open your browser and navigate to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

## 📂 Project Structure

```
├── app.py                      # FastAPI Web Server & API Endpoints
├── main.py                     # CLI Entry point & Initialization logic
├── public/                     # Frontend Web UI files
│   ├── index.html              
│   ├── style.css               
│   └── script.js               
├── src/                        # Core RAG Logic
│   ├── config.py               # Environment & Paths
│   ├── ingestion/              # Loaders, chunkers, and Scraper
│   ├── llm/                    # Query rewriting and Answer generation
│   └── retrieval/              # Hybrid search & Cross-Encoder re-ranking
└── data/documents/             # Local PDFs, Images, and Text files
```

## 🤝 Integration
This system is completely decoupled. To add this chatbot to your official university website, simply host the FastAPI backend on a cloud server and embed the `public/` directory HTML directly into your site as an `<iframe>` or a floating widget!

---
*Built with ❤️ for UET Mardan.*
