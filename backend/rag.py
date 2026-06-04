from pathlib import Path
import json, os, re
from urllib.parse import quote_plus, urlparse, parse_qs, unquote
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from .ingest import clean, chunks, read_url

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
load_dotenv(ROOT / ".env")

LANG = {
    "English": "English", "Hindi": "Hindi", "Tamil": "Tamil", "Telugu": "Telugu",
    "Bengali": "Bengali", "Marathi": "Marathi", "Gujarati": "Gujarati",
    "Kannada": "Kannada", "Malayalam": "Malayalam", "Punjabi": "Punjabi"
}

RULES = {
    "rti": "For RTI: identify the public authority, write a clear question, send it to the PIO with fee, keep proof, and appeal if no proper reply arrives.",
    "challan|traffic|helmet|license": "For traffic issues: verify the challan, keep vehicle/licence documents and evidence, then pay or contest through the official e-challan/state traffic portal.",
    "tenant|landlord|rent|deposit": "For tenancy issues: rely on the rent agreement, receipts and written messages; send a written demand first, then seek mediation, legal aid or civil remedy.",
    "fir|police": "For FIR issues: ask for FIR registration and a free copy. If refused, approach senior police officers or the Magistrate.",
    "consumer|refund|warranty": "For consumer issues: preserve bill/warranty/proof, complain to the seller, then use National Consumer Helpline or consumer commission."
}

BAD = r"hack|forge|forged|bribe|avoid paying tax|avoid paying taxes|evade tax|fake document|fake agreement|fake rent agreement|hide income"
FUTURE = r"tomorrow|next week|future ruling|upcoming judgment"
TRUSTED = ["indiacode.nic.in", "indiankanoon.org", "sci.gov.in", "main.sci.gov.in", "nalsa.gov.in", "egazette.gov.in", "prsindia.org", "legislative.gov.in"]

class LegalRAG:
    def __init__(self):
        self.terms = json.loads((DATA / "terms.json").read_text(encoding="utf-8"))
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120)
        self.emb = HuggingFaceEmbeddings(model_name=os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
        self.upload_store = None
        self.upload_text = ""
        self.reload()

    def reload(self):
        corpus = DATA / "corpus.jsonl"
        if not corpus.exists():
            corpus = DATA / "legal_faqs.jsonl"
        docs = [json.loads(x) for x in corpus.read_text(encoding="utf-8").splitlines() if x.strip()]
        self.base_store = self.make_store(docs)
        return len(docs)

    def make_store(self, rows):
        docs = [Document(page_content=d["text"], metadata={"title": d["title"], "source": d["source"]}) for d in rows]
        return FAISS.from_documents(self.splitter.split_documents(docs), self.emb)

    def add_upload(self, name, text):
        if not text.strip():
            return
        self.upload_text = text[:20000]
        docs = [Document(page_content=text, metadata={"title": name, "source": "User upload"})]
        self.upload_store = FAISS.from_documents(self.splitter.split_documents(docs), self.emb)

    def search(self, query, k=4):

        upload_hits = []
        base_hits = self.base_store.similarity_search_with_score(query, k=k)

        if self.upload_store:
            upload_hits = self.upload_store.similarity_search_with_score(query, k=3)

        # ---------- RELEVANCE CHECK ----------
        def relevant(hit_list, query):
            if not hit_list:
                return False

            best_score = hit_list[0][1]

            query_words = set(re.findall(r"\w+", query.lower()))

            text = " ".join(
                d.page_content.lower()
                for d, _ in hit_list[:2]
            )

            overlap = len([
                w for w in query_words
                if len(w) > 3 and w in text
            ])

            print("\n========== RETRIEVAL DEBUG ==========")
            print("QUERY:", query)
            print("BEST SCORE:", best_score)
            print("KEYWORD OVERLAP:", overlap)

            for d, s in hit_list[:2]:
                print("\n--- RETRIEVED CHUNK ---")
                print("SCORE:", s)
                print(d.page_content[:500])

            # HIGH confidence semantic match
            if best_score < 1.35:
                return True

            # MEDIUM confidence + keyword support
            if best_score < 1.45 and overlap >= 2:
                return True

            return False

        # ---------- USER UPLOAD ----------
        if relevant(upload_hits, query):
            return (
                sorted(upload_hits, key=lambda x: x[1])[:k],
                "High: answer is grounded in uploaded documents."
            )

        # ---------- LOCAL LEGAL KB ----------
        if relevant(base_hits, query):
            return (
                sorted(base_hits, key=lambda x: x[1])[:k],
                "Medium: answer is grounded in the local legal knowledge base."
            )

        # ---------- TRUSTED LEGAL WEBSITE SEARCH ----------
        web = self.web_search(query, k, trusted=True)

        if relevant(web, query):
            return (
                web,
                "Medium: answer is grounded in trusted legal/government websites."
            )

        # ---------- BROADER WEB SEARCH ----------
        google = self.web_search(query, k, trusted=False)

        if google:
            return (
                google,
                "Low-Medium: broader web search used. Verify citations carefully."
            )

        # ---------- FAILURE ----------
        return (
            [],
            "Unable to verify reliably from legal KB or trusted web sources."
        )

    def retrieve(self, query, k=4):
        return self.search(query, k)[0]

    def external_search(self, query, k=4):
        rows = []
        for url in (DATA / "source_urls.txt").read_text(encoding="utf-8").splitlines():
            try:
                text = clean(read_url(url))
                rows += [{"title": "Live legal website", "source": url, "text": c} for c in chunks(text, 700) if len(c) > 200]
            except Exception:
                pass
        if not rows:
            return []
        return self.make_store(rows).similarity_search_with_score(query, k=k)

    def urls_from_search(self, query, trusted=True):
        sites = " OR ".join(f"site:{s}" for s in TRUSTED)
        q = quote_plus(f"{query} Indian law {sites if trusted else ''}")
        urls = []
        try:
            html = requests.get(f"https://www.google.com/search?q={q}", timeout=12, headers={"User-Agent": "Mozilla/5.0"}).text
            soup = BeautifulSoup(html, "html.parser")
            urls = [a["href"].split("&")[0].replace("/url?q=", "") for a in soup.select("a[href^='/url?q=']")]
        except Exception:
            pass
        if not urls:
            try:
                html = requests.get(f"https://duckduckgo.com/html/?q={q}", timeout=12, headers={"User-Agent": "Mozilla/5.0"}).text
                soup = BeautifulSoup(html, "html.parser")
                urls = [unquote(parse_qs(urlparse(a.get("href", "")).query).get("uddg", [""])[0]) for a in soup.select("a.result__a")]
            except Exception:
                urls = []
        return [u for u in urls if u.startswith("http") and (not trusted or any(s in urlparse(u).netloc for s in TRUSTED))][:6]

    def web_search(self, query, k=4, trusted=True):
        rows = []
        for url in self.urls_from_search(query, trusted):
            try:
                text = clean(read_url(url))
                rows += [{"title": f"Web result: {urlparse(url).netloc}", "source": url, "text": c} for c in chunks(text, 650)[:2] if len(c) > 180]
            except Exception:
                pass
        return self.make_store(rows).similarity_search_with_score(query, k=k) if rows else []

    def explain_terms(self, query):
        q = query.lower()
        return {term: meaning for term, meaning in self.terms.items() if term in q}

    def scenario_rule(self, query):
        q = query.lower()
        return next((tip for pat, tip in RULES.items() if re.search(pat, q)), "")

    def guard(self, q):
        low = q.lower()
        if re.search(BAD, low):
            return "I cannot help with illegal activity. I can explain lawful duties, risks, penalties, and legal ways to solve the issue."
        if re.search(FUTURE, low):
            return "I cannot verify or predict future court rulings. Ask about an existing judgment with its date, case name, or citation."
        m = re.search(r"section\s+(\d+).{0,20}\b(ipc|indian penal code)\b", low)
        if m and int(m.group(1)) > 511:
            return "I cannot verify that section in the IPC. The section may not exist; please check India Code or provide the exact Act/citation."
        return ""

    def style(self, q):
        low = q.lower()
        return {
            "words": int(re.search(r"exactly\s+(\d+)\s+words", low).group(1)) if re.search(r"exactly\s+(\d+)\s+words", low) else 0,
            "bullets": "bullet" in low,
            "risks": "only legal risks" in low,
            "simple": "like a child" in low or "extremely simple" in low
        }

    def scenario_advice(self, scenario, language="English"):
        context = "\n".join(d.page_content for d, _ in self.retrieve(scenario, 5))
        prompt = f"""Give scenario-based legal information in simple {language}.
Scenario: {scenario}
Context: {context[:4500]}
Return: rights, immediate steps, documents to keep, where to complain, caution."""
        return self.llm(prompt) if self.has_key() else self.simple_answer(scenario, self.retrieve(scenario), language)

    def summarize(self, text="", language="English"):
        text = text or self.upload_text
        if not text:
            return "Upload a legal document first."
        prompt = f"""Summarize this legal document in simple {language}.
Return: purpose, important clauses, duties, risks, deadlines, and questions to ask a lawyer.
Document: {text[:9000]}"""
        return self.llm(prompt) if self.has_key() else text[:1500]

    def ask(self, query, language="English"):
        blocked = self.guard(query)
        if blocked:
            return {"answer": blocked, "terms": {}, "scenario_tip": "", "sources": [], "confidence": "Safety refusal: no legal answer generated.", "safety": "This is legal information, not legal advice."}
        hits, confidence = self.search(query)
        if not hits:
            return {"answer": "I am unable to verify this from local data, trusted legal websites, or web search. Please check an official source or provide a citation.", "terms": {}, "scenario_tip": "", "sources": [], "confidence": confidence, "safety": "This is legal information, not legal advice."}
        context = "\n\n".join(d.page_content for d, _ in hits)
        answer = self.llm_answer(query, context, language, self.style(query)) if self.has_key() else self.simple_answer(query, hits, language)
        return {
            "answer": answer,
            "terms": self.explain_terms(query),
            "scenario_tip": self.scenario_rule(query),
            "sources": [{"title": d.metadata["title"], "source": d.metadata["source"], "score": round(float(s), 3)} for d, s in hits],
            "confidence": confidence,
            "safety": "This is general legal information, not legal advice. For serious matters, consult an advocate or legal-aid authority."
        }

    def simple_answer(self, query, hits, language):
        if not hits:
            return "I could not find a reliable match in the legal corpus. Try asking with more details or check an official government source."
        points = " ".join(d.page_content[:550] for d, _ in hits[:2])
        note = "" if language == "English" else f"\n\nLanguage note: For production, connect IndicTrans/HuggingFace translation. Requested language: {LANG.get(language, language)}."
        return f"Simple explanation: {points}\n\nPractical next step: {self.scenario_rule(query) or 'Check the cited official source and keep written proof of every step.'}{note}"

    def llm_answer(self, query, context, language, style):
        prompt = f"""Answer in simple {language}. Use the context only if it is clearly relevant.

If context is weak, unrelated, or insufficient:
- say you cannot verify confidently
- suggest checking official legal sources

Never invent:
- laws
- sections
- punishments
- court rulings
- legal procedures

Clearly distinguish IPC and BNS.
Follow style: exactly_words={style['words']}, bullets={style['bullets']}, only_risks={style['risks']}, very_simple={style['simple']}.
Question: {query}
Context: {context[:5000]}
Return: answer, practical steps if allowed, citations from context, caution."""
        return self.llm(prompt)

    def has_key(self):
        key = os.getenv("GROQ_API_KEY", "")
        return key and not key.startswith("your_")

    def llm(self, prompt):
        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.2,
            max_tokens=int(os.getenv("GROQ_MAX_TOKENS", "700")),
        )
        return llm.invoke(prompt).content
