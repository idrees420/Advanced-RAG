import os
import pytesseract
from PIL import Image
from pathlib import Path

from langchain_community.document_loaders import (
    PyPDFLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredHTMLLoader,
    TextLoader,
)
from langchain_core.documents import Document

from src.config import TESSERACT_PATH

# Tell pytesseract where the Tesseract engine is (Windows only)
if TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ── Supported file extensions ─────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    ".pdf":  "pdf",
    ".docx": "word",
    ".doc":  "word",
    ".html": "html",
    ".htm":  "html",
    ".txt":  "text",
    ".png":  "image",
    ".jpg":  "image",
    ".jpeg": "image",
    ".tiff": "image",
    ".bmp":  "image",
}


def load_pdf(file_path: str) -> list[Document]:
    """
    Loads a PDF file page by page.
    Each page becomes its own Document object with metadata
    like the source filename and page number.
    """
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print(f"  [PDF] Loaded {len(docs)} pages from {Path(file_path).name}")
    return docs


def load_word(file_path: str) -> list[Document]:
    """
    Loads a Word document (.docx or .doc).
    Unstructured handles the messy formatting for us.
    """
    loader = UnstructuredWordDocumentLoader(file_path)
    docs = loader.load()
    print(f"  [WORD] Loaded {len(docs)} section(s) from {Path(file_path).name}")
    return docs


def load_html(file_path: str) -> list[Document]:
    """
    Loads a locally saved HTML file.
    For live websites, we use the web scraper (scraper.py).
    """
    loader = UnstructuredHTMLLoader(file_path)
    docs = loader.load()
    print(f"  [HTML] Loaded {len(docs)} section(s) from {Path(file_path).name}")
    return docs


def load_text(file_path: str) -> list[Document]:
    """
    Loads a plain .txt file.
    """
    loader = TextLoader(file_path, encoding="utf-8")
    docs = loader.load()
    print(f"  [TEXT] Loaded {len(docs)} document(s) from {Path(file_path).name}")
    return docs


def load_image(file_path: str) -> list[Document]:
    """
    Extracts text from an image using OCR (Optical Character Recognition).

    How OCR works:
    - The image is opened with Pillow (PIL)
    - Tesseract scans the image pixel by pixel
    - It recognizes letter shapes and outputs a text string
    - We wrap that text in a Document object with metadata

    This works for scanned PDFs saved as images, screenshots,
    photos of documents, diagrams with labels, etc.
    """
    image = Image.open(file_path)
    extracted_text = pytesseract.image_to_string(image)

    if not extracted_text.strip():
        print(f"  [IMAGE] Warning: no text found in {Path(file_path).name}")
        return []

    doc = Document(
        page_content=extracted_text,
        metadata={
            "source": file_path,
            "type":   "image",
            "file":   Path(file_path).name,
        }
    )
    print(f"  [IMAGE] Extracted {len(extracted_text)} characters from {Path(file_path).name}")
    return [doc]


def load_single_file(file_path: str) -> list[Document]:
    """
    Detects file type by extension and routes to the right loader.
    This is the main entry point for loading a single file.
    """
    ext = Path(file_path).suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        print(f"  [SKIP] Unsupported file type: {ext}")
        return []

    file_type = SUPPORTED_EXTENSIONS[ext]

    if file_type == "pdf":
        return load_pdf(file_path)
    elif file_type == "word":
        return load_word(file_path)
    elif file_type == "html":
        return load_html(file_path)
    elif file_type == "text":
        return load_text(file_path)
    elif file_type == "image":
        return load_image(file_path)
    else:
        return []


def load_directory(directory_path: str) -> list[Document]:
    """
    Scans an entire folder and loads every supported file inside it.
    This is what we'll call to ingest the entire data/documents/ folder
    in one shot.
    """
    all_docs = []
    directory = Path(directory_path)

    if not directory.exists():
        print(f"Directory not found: {directory_path}")
        return []

    files = [f for f in directory.rglob("*") if f.is_file()]
    print(f"\nFound {len(files)} file(s) in {directory_path}")

    for file_path in files:
        print(f"Loading: {file_path.name}")
        docs = load_single_file(str(file_path))
        all_docs.extend(docs)

    print(f"\nTotal documents loaded: {len(all_docs)}")
    return all_docs