# AI Lawyer - Indian Legal RAG Chatbot

A small FastAPI + Streamlit project that answers Indian legal-awareness questions with Retrieval Augmented Generation (RAG), citations, simple language, local-language output, legal-term explanations, and safe scenario guidance.

> This is legal information, not a lawyer. For urgent or personal legal disputes, contact a licensed advocate or legal-aid authority.

## Features

- RAG over Indian law FAQs and scraped public legal pages
- Government source integration: India Code, MoRTH, consumer/legal public pages
- Users can ask directly without uploading files
- Optional document upload adds extra context to the same semantic search
- Local-language responses: English, Hindi, Tamil, Telugu, Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi
- Legal-term explainer from a small glossary
- Scenario rules for common needs such as RTI, traffic challan, tenant deposit, FIR, and consumer complaint
- Short, clean backend and frontend code

## Project Structure

```text
ai-lawyer-rag/
  backend/
    ingest.py      # Builds data/corpus.jsonl from FAQs + source URLs
    main.py        # FastAPI app
    rag.py         # LangChain + HuggingFace embeddings + Groq answer model
  data/
    legal_faqs.jsonl
    source_urls.txt
    terms.json
  frontend/
    app.py         # Streamlit UI
  requirements.txt
```

## Setup

```bash
cd ai-lawyer-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Build the RAG Dataset

The project works even without upload because it starts with `data/legal_faqs.jsonl`. To create a larger semantic corpus from public legal websites:

```bash
python backend/ingest.py
```

This reads `data/source_urls.txt`, scrapes text from the pages/PDFs, and writes `data/corpus.jsonl`.
You can also click **Refresh legal websites** in the Streamlit sidebar after the backend is running.

## Run

Terminal 1:

```bash
uvicorn backend.main:app --reload --port 8010
```

Terminal 2:

```bash
streamlit run frontend/app.py
```

## Groq + HuggingFace RAG

Add your real Groq key in `.env`. The project already includes the requested model name:

```bash
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
HF_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
GROQ_MAX_TOKENS=700
RATE_LIMIT_REQUESTS=60
RATE_LIMIT_WINDOW=60
```

Uploaded `.txt` and `.pdf` files are embedded with HuggingFace embeddings through LangChain and added to the same RAG search.

## Example Questions

- How do I file an RTI?
- What can I do if my landlord does not return my deposit?
- Explain FIR in simple words.
- I got a traffic challan but I think it is wrong. What should I do?
- What are my consumer rights if a shop refuses refund?
