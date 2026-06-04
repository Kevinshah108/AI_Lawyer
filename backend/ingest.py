from io import BytesIO
from pathlib import Path
import json, re, requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

def clean(text):
    return re.sub(r"\s+", " ", text).strip()

def chunks(text, size=900):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]

def read_url(url):
    res = requests.get(url, timeout=25, headers={"User-Agent": "AI-Lawyer-RAG/1.0"})
    res.raise_for_status()
    if "pdf" in res.headers.get("content-type", "") or url.lower().endswith(".pdf"):
        pdf = PdfReader(BytesIO(res.content))
        return "\n".join(page.extract_text() or "" for page in pdf.pages)
    soup = BeautifulSoup(res.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(" ")

def build():
    docs = []
    for line in (DATA / "legal_faqs.jsonl").read_text(encoding="utf-8").splitlines():
        docs.append(json.loads(line))

    for url in (DATA / "source_urls.txt").read_text(encoding="utf-8").splitlines():
        if not url.strip():
            continue
        try:
            for i, part in enumerate(chunks(clean(read_url(url)))):
                if len(part) > 200:
                    docs.append({"title": f"Public legal source {i+1}", "source": url, "text": part})
        except Exception as exc:
            print(f"Skipped {url}: {exc}")

    with (DATA / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    return len(docs)

def main():
    print(f"Saved {build()} documents to data/corpus.jsonl")

if __name__ == "__main__":
    main()
