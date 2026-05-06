import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from langchain_core.documents import Document


def scrape_url(url: str) -> list[Document]:
    """
    Scrapes a single URL and returns its text as a Document.

    How it works:
    - requests fetches the raw HTML from the URL (like your browser does)
    - BeautifulSoup parses that HTML into a tree structure
    - We remove noise tags (scripts, styles, navbars, footers)
    - We extract clean readable text
    - We wrap it in a Document with the URL as metadata
    """
    print(f"  [WEB] Scraping: {url}")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"  [WEB] Failed to fetch {url}: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove tags that contain noise, not real content
    for tag in soup(["script", "style", "nav", "footer",
                     "header", "aside", "form", "noscript"]):
        tag.decompose()

    # Extract clean text — get_text joins all remaining text nodes
    # separator="\n" puts each block on its own line
    # strip=True removes leading/trailing whitespace from each line
    text = soup.get_text(separator="\n", strip=True)

    # Remove blank lines
    lines = [line for line in text.splitlines() if line.strip()]
    clean_text = "\n".join(lines)

    if not clean_text:
        print(f"  [WEB] Warning: no text extracted from {url}")
        return []

    doc = Document(
        page_content=clean_text,
        metadata={
            "source": url,
            "type":   "website",
            "domain": urlparse(url).netloc,
        }
    )

    print(f"  [WEB] Extracted {len(clean_text)} characters from {url}")
    return [doc]


def scrape_multiple_urls(urls: list[str]) -> list[Document]:
    """
    Scrapes a list of URLs and returns all Documents.
    Use this when you want to ingest several pages at once.
    """
    all_docs = []
    print(f"\nScraping {len(urls)} URL(s)...")

    for url in urls:
        docs = scrape_url(url)
        all_docs.extend(docs)

    print(f"Total web documents loaded: {len(all_docs)}")
    return all_docs


def scrape_website_deep(start_url: str, max_pages: int = 10) -> list[Document]:
    """
    Crawls a website starting from one URL and follows internal links.
    This is useful when you want to ingest an entire documentation site
    or a multi-page article series.

    How it works:
    - We keep a "to visit" queue and a "visited" set
    - We scrape the start URL, find all <a href="..."> links on that page
    - We add internal links (same domain) to the queue
    - We repeat until we hit max_pages
    """
    domain = urlparse(start_url).netloc
    visited = set()
    to_visit = [start_url]
    all_docs = []

    print(f"\nDeep crawling {domain} (max {max_pages} pages)...")

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)

        if url in visited:
            continue

        visited.add(url)
        docs = scrape_url(url)
        all_docs.extend(docs)

        # Find all links on this page and add internal ones to the queue
        try:
            response = requests.get(url, timeout=10)
            soup = BeautifulSoup(response.text, "html.parser")

            for a_tag in soup.find_all("a", href=True):
                full_url = urljoin(url, a_tag["href"])
                parsed  = urlparse(full_url)

                # Only follow links on the same domain, ignore anchors/queries
                if (parsed.netloc == domain
                        and full_url not in visited
                        and not parsed.fragment
                        and parsed.scheme in ("http", "https")):
                    to_visit.append(full_url)

        except Exception:
            pass

    print(f"Deep crawl complete. Scraped {len(visited)} page(s), "
          f"got {len(all_docs)} document(s).")
    return all_docs