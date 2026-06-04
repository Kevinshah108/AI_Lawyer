import importlib
import sys

from fastapi.testclient import TestClient


class FakeRAG:
    def __init__(self):
        self.terms = {"fir": "First Information Report"}

    def ask(self, question, language):
        return {
            "answer": f"Answer for: {question}",
            "terms": {},
            "scenario_tip": "",
            "sources": [{"title": "Test source", "source": "Test", "score": 0.1}],
            "confidence": "Test confidence",
            "safety": "This is legal information, not legal advice.",
        }

    def reload(self):
        return 2

    def add_upload(self, name, text):
        self.upload_name = name
        self.upload_text = text

    def summarize(self, text, language):
        return f"Summary in {language}: {text[:20]}"

    def scenario_advice(self, question, language):
        return f"Advice for: {question}"


def client(monkeypatch):
    import backend.rag as rag_module

    monkeypatch.setattr(rag_module, "LegalRAG", FakeRAG)
    sys.modules.pop("backend.main", None)
    main = importlib.import_module("backend.main")
    return TestClient(main.app)


def test_home_returns_app_name(monkeypatch):
    response = client(monkeypatch).get("/")

    assert response.status_code == 200
    assert response.json()["name"] == "AI Lawyer RAG"


def test_ask_returns_answer_sources_and_safety(monkeypatch):
    response = client(monkeypatch).post("/ask", json={"question": "How do I file RTI?", "language": "English"})
    data = response.json()

    assert response.status_code == 200
    assert "RTI" in data["answer"]
    assert data["sources"]
    assert "not legal advice" in data["safety"]


def test_term_lookup(monkeypatch):
    response = client(monkeypatch).get("/terms/fir")

    assert response.status_code == 200
    assert response.json()["meaning"] == "First Information Report"


def test_text_upload(monkeypatch):
    response = client(monkeypatch).post(
        "/upload",
        files={"file": ("sample.txt", b"This is a sample legal document.", "text/plain")},
    )

    assert response.status_code == 200
    assert "Uploaded and embedded sample.txt" in response.json()["message"]


def test_summarize_text_file(monkeypatch):
    response = client(monkeypatch).post(
        "/summarize",
        data={"language": "English"},
        files={"file": ("sample.txt", b"This document has important clauses.", "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["summary"].startswith("Summary in English")


def test_scenario_endpoint(monkeypatch):
    response = client(monkeypatch).post("/scenario", json={"question": "Police refused FIR", "language": "English"})

    assert response.status_code == 200
    assert "Police refused FIR" in response.json()["advice"]
    assert "not legal advice" in response.json()["safety"]


def test_rate_limit_returns_429(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW", "60")
    test_client = client(monkeypatch)

    assert test_client.get("/").status_code == 200
    assert test_client.get("/").status_code == 200

    response = test_client.get("/")

    assert response.status_code == 429
    assert "Too many requests" in response.json()["detail"]
