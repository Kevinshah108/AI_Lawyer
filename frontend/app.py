import requests
import streamlit as st

API = "http://localhost:8020"
LANGS = ["English", "Hindi", "Tamil", "Telugu", "Bengali", "Marathi", "Gujarati", "Kannada", "Malayalam", "Punjabi"]

def post_json(path, **kwargs):
    try:
        res = requests.post(f"{API}{path}", timeout=120, **kwargs)
        res.raise_for_status()
        return res.json()
    except requests.exceptions.ConnectionError:
        st.error("Backend is not running. Start it with: uvicorn backend.main:app --reload --port 8020")
    except requests.exceptions.JSONDecodeError:
        st.error(f"Backend did not return JSON:\n\n{res.text[:800]}")
    except requests.exceptions.RequestException as e:
        st.error(f"Backend error: {e}\n\n{getattr(e.response, 'text', '')[:800]}")
    return None

st.set_page_config(page_title="AI Lawyer", page_icon="AI", layout="centered")
st.title("AI Lawyer")
st.caption("Simple Indian legal information with RAG, citations and safety checks.")

with st.sidebar:
    language = st.selectbox("Response language", LANGS)
    if st.button("Refresh legal websites", use_container_width=True):
        data = post_json("/refresh")
        if data:
            st.success(data["message"])
    uploaded = st.file_uploader("Optional: add your own text/PDF", type=["txt", "pdf"])
    if uploaded and st.button("Embed upload", use_container_width=True):
        files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
        data = post_json("/upload", files=files)
        if data:
            st.success(data["message"])
    st.info("Not legal advice. For personal disputes, contact an advocate or legal-aid authority.")

chat, summary, scenario = st.tabs(["Chat", "Summarize Document", "Scenario Advice"])

with chat:
    question = st.text_area("Ask about RTI, traffic rules, tenancy, FIR, consumer rights...", height=120)
    if st.button("Ask", type="primary", use_container_width=True) and question.strip():
        with st.spinner("Searching uploaded docs, knowledge base, then legal websites..."):
            data = post_json("/ask", json={"question": question, "language": language})

        if not data:
            st.stop()

        st.subheader("Answer")
        st.write(data["answer"])

        if data.get("scenario_tip"):
            st.subheader("Quick Scenario Tip")
            st.success(data["scenario_tip"])

        if data.get("terms"):
            st.subheader("Legal Terms")
            for term, meaning in data["terms"].items():
                st.write(f"**{term.title()}**: {meaning}")

        st.subheader("Sources")
        for src in data.get("sources", []):
            st.write(f"- **{src['title']}** | {src['source']} | match {src['score']}")

        st.subheader("Confidence")
        st.info(data.get("confidence", "No confidence note returned."))

        st.warning(data["safety"])

with summary:
    doc = st.file_uploader("Upload legal document to summarize", type=["txt", "pdf"], key="sum")
    if st.button("Summarize", use_container_width=True) and doc:
        files = {"file": (doc.name, doc.getvalue(), doc.type)}
        data = post_json("/summarize", files=files, data={"language": language})
        if data:
            st.subheader("Document Summary")
            st.write(data["summary"])

with scenario:
    case = st.text_area("Describe your situation", height=140)
    if st.button("Get Scenario Advice", use_container_width=True) and case.strip():
        data = post_json("/scenario", json={"question": case, "language": language})
        if data:
            st.subheader("Scenario-Based Legal Information")
            st.write(data["advice"])
            st.warning(data["safety"])
