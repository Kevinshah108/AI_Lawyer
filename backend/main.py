from io import BytesIO
import os
from time import time
from fastapi import FastAPI
from fastapi import Request
from fastapi import UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pypdf import PdfReader
from .ingest import build
from .rag import LegalRAG, LANG

app = FastAPI(title="AI Lawyer RAG")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
rag = LegalRAG()

RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", "60"))
visitors: dict[str, list[float]] = {}


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    ip = request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()
    now = time()
    recent = [hit for hit in visitors.get(ip, []) if now - hit < RATE_LIMIT_WINDOW]

    if len(recent) >= RATE_LIMIT_REQUESTS:
        return JSONResponse(
            status_code=429,
            content={"detail": f"Too many requests. Try again after {RATE_LIMIT_WINDOW} seconds."},
        )

    visitors[ip] = recent + [now]
    return await call_next(request)

class Query(BaseModel):
    question: str
    language: str = "English"

class TextIn(BaseModel):
    text: str = ""
    language: str = "English"

@app.get("/")
def home():
    return {"name": "AI Lawyer RAG", "languages": list(LANG)}

@app.post("/ask")
def ask(q: Query):
    return rag.ask(q.question, q.language)

@app.post("/refresh")
def refresh():
    docs = build()
    rag.reload()
    return {"message": f"Knowledge base refreshed with {docs} documents from FAQs and legal websites."}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    raw = await file.read()
    if file.filename.lower().endswith(".pdf"):
        text = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(raw)).pages)
    else:
        text = raw.decode("utf-8", errors="ignore")
    rag.add_upload(file.filename, text)
    return {"message": f"Uploaded and embedded {file.filename}"}

@app.post("/summarize")
async def summarize(file: UploadFile | None = File(None), language: str = Form("English")):
    text = ""
    if file:
        raw = await file.read()
        text = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(raw)).pages) if file.filename.lower().endswith(".pdf") else raw.decode("utf-8", errors="ignore")
    return {"summary": rag.summarize(text, language)}

@app.post("/scenario")
def scenario(q: Query):
    return {"advice": rag.scenario_advice(q.question, q.language), "safety": "This is legal information, not legal advice."}

@app.get("/terms/{word}")
def term(word: str):
    meaning = rag.terms.get(word.lower())
    return {"word": word, "meaning": meaning or "No glossary match found."}
