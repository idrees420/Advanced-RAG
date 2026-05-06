import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from langchain_community.document_loaders import SitemapLoader, PyPDFLoader
import tempfile
import warnings
warnings.filterwarnings("ignore", message="Unverified HTTPS request")

def get_website_text(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
    try:
        if url.lower().endswith(".pdf"):
            response = requests.get(url, headers=headers, timeout=10, verify=False)
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            loader = PyPDFLoader(tmp_path)
            pages = loader.load()
            
            text = "\n".join([p.page_content for p in pages]).strip()
            if len(text) < 50:
                print(f"  [PDF OCR] No text found in {url}. Running Optical Character Recognition...")
                import fitz
                import pytesseract
                from PIL import Image
                import io
                from src.config import TESSERACT_PATH
                if TESSERACT_PATH:
                    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH
                doc = fitz.open(tmp_path)
                ocr_text = []
                for page in doc:
                    pix = page.get_pixmap(dpi=150)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    page_text = pytesseract.image_to_string(img)
                    ocr_text.append(page_text)
                text = "\n".join(ocr_text)
                
            try:
                os.remove(tmp_path)
            except:
                pass
            return text

        response = requests.get(url, headers=headers, timeout=10, verify=False)
        response.raise_for_status()
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return ""

    soup = BeautifulSoup(response.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    
    return soup.get_text(separator="\n", strip=True)

def search_website(query: str, base_url: str) -> str:
    sitemap_url = f"{base_url.rstrip('/')}/sitemap.xml"
    urls = []
    
    try:
        os.environ["USER_AGENT"] = "Mozilla/5.0 (compatible; RAGBot/1.0)"
        loader = SitemapLoader(web_path=sitemap_url, is_local=False)
        
        headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
        resp = requests.get(sitemap_url, headers=headers, timeout=10, verify=False)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.content, "xml")
            for ele in loader.parse_sitemap(soup):
                if 'loc' in ele and ele['loc']:
                    urls.append(ele['loc'])
    except Exception as e:
        print(f"Sitemap failed: {e}")

    if not urls:
        try:
            headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
            resp = requests.get(base_url, headers=headers, timeout=10, verify=False)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.content, "lxml")
                for a in soup.find_all("a", href=True):
                    href = a["href"]
                    full_url = urljoin(base_url, href)
                    urls.append(full_url)
                    
                    if "download" in href.lower():
                        try:
                            d_resp = requests.get(full_url, headers=headers, timeout=10, verify=False)
                            if d_resp.status_code == 200:
                                d_soup = BeautifulSoup(d_resp.content, "lxml")
                                for d_a in d_soup.find_all("a", href=True):
                                    urls.append(urljoin(full_url, d_a["href"]))
                        except Exception:
                            pass
        except Exception as e:
            print(f"Homepage link extraction failed: {e}")

    base_domain = urlparse(base_url).netloc
    strict_urls = list(set([u for u in urls if base_domain in urlparse(u).netloc]))
    
    keywords = [word.lower() for word in query.split() if len(word) > 2]
    
    def score_url(url):
        url_lower = url.lower()
        return sum(1 for kw in keywords if kw in url_lower)
        
    scored_urls = sorted([(score_url(u), u) for u in strict_urls], key=lambda x: x[0], reverse=True)
    
    top_urls = [u for score, u in scored_urls[:3]]
    print(f"  [Fallback] Top URLs to scrape: {top_urls}")
    
    all_texts = []
    for u in top_urls:
        text = get_website_text(u)
        if text:
            all_texts.append(text)
            
    combined_text = "\n\n".join(all_texts)
    
    return combined_text[:6000]

def answer_from_website(query: str, context: str, llm) -> str:
    from langchain_core.messages import HumanMessage
    
    prompt = f"Using only the following website content, answer the question. If the answer is not in the content, say you could not find it.\n\nContent: {context}\n\nQuestion: {query}"
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content.strip()
