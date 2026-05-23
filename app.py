from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.rag import DocumentStore, build_prompt, extractive_answer, format_sources, read_uploaded_file


try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from google import genai
    from google.genai import errors as genai_errors
except ImportError:  # pragma: no cover
    genai = None
    genai_errors = None


if load_dotenv:
    load_dotenv()


st.set_page_config(page_title="AI RAG Chatbot", layout="wide")

DEFAULT_DOCUMENT = Path("data/budget_speech.pdf")


def get_store() -> DocumentStore:
    if "store" not in st.session_state:
        st.session_state.store = DocumentStore()
    return st.session_state.store


def build_store(documents) -> DocumentStore:
    store = DocumentStore()
    store.add_documents(documents)
    return store


def load_default_document() -> list[tuple[str, object]]:
    return [(DEFAULT_DOCUMENT.name, read_uploaded_file(DEFAULT_DOCUMENT.name, DEFAULT_DOCUMENT.read_bytes()))]


def make_search_query(question: str, messages: list[dict[str, str]]) -> str:
    previous_user_questions = [message["content"] for message in messages if message["role"] == "user"]
    if len(previous_user_questions) < 2:
        return question

    last_question = previous_user_questions[-2]
    follow_up_terms = {"it", "that", "this", "they", "them", "simpler", "explain", "more", "detail"}
    if follow_up_terms.intersection(question.lower().split()):
        return f"{last_question}\nFollow-up question: {question}"

    return question


def generate_answer(question: str, results, history: list[dict[str, str]]) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

    if not api_key or genai is None:
        return extractive_answer(question, results)

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=build_prompt(question, results, history),
        )
        return response.text or "No answer generated."
    except Exception as error:
        if genai_errors and isinstance(error, genai_errors.ClientError):
            if getattr(error, "code", None) == 429:
                return (
                    "Gemini quota is currently exhausted, so I used local document retrieval instead.\n\n"
                    + extractive_answer(question, results)
                )

        return (
            "Gemini could not generate a response right now, so I used local document retrieval instead.\n\n"
            + extractive_answer(question, results)
        )


st.markdown(
    """
    <style>
    .block-container {
        max-width: 980px;
        padding-top: 2.5rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    .assistant-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.35rem 0.7rem;
        border: 1px solid rgba(255, 255, 255, 0.16);
        border-radius: 999px;
        color: #d8dee9;
        font-size: 0.9rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    st.caption("Upload one or more PDFs. Indexing starts automatically.")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    include_sample = st.checkbox("Include Budget Speech sample", value=True)

    documents = []
    loaded_sources = []

    if include_sample:
        documents.extend(load_default_document())
        loaded_sources.append(DEFAULT_DOCUMENT.name)

    for uploaded_file in uploaded_files or []:
        documents.append((uploaded_file.name, read_uploaded_file(uploaded_file.name, uploaded_file.getvalue())))
        loaded_sources.append(uploaded_file.name)

    upload_signature = (
        include_sample,
        tuple((uploaded_file.name, uploaded_file.size) for uploaded_file in uploaded_files or []),
    )

    if st.session_state.get("upload_signature") != upload_signature:
        st.session_state.store = build_store(documents)
        st.session_state.loaded_sources = loaded_sources
        st.session_state.upload_signature = upload_signature
        st.session_state.messages = []

    store = get_store()

    st.divider()
    st.subheader("Index Status")
    st.metric("Documents", len(st.session_state.get("loaded_sources", [])))
    st.metric("Chunks", len(store.chunks))

    if st.session_state.get("loaded_sources"):
        st.caption("Indexed files")
        for source in st.session_state.loaded_sources:
            st.write(f"- {source}")
    else:
        st.warning("Upload a PDF or include the sample document.")

    st.divider()
    st.subheader("Chat History")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    for message in st.session_state.messages[-6:]:
        label = "You" if message["role"] == "user" else "Assistant"
        preview = message["content"].replace("\n", " ")[:70]
        st.caption(f"{label}: {preview}")

store = get_store()

st.markdown('<div class="assistant-badge">AI Document Assistant</div>', unsafe_allow_html=True)
st.title("AI Chatbot with RAG")
st.caption("Upload PDFs, ask follow-up questions, and get answers with source citations.")

st.subheader("Chat")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your PDFs")
if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    if not store.chunks:
        answer = "Please upload at least one PDF or enable the sample document before asking questions."
    else:
        search_query = make_search_query(question, st.session_state.messages)
        results = store.search(search_query, top_k=5)
        with st.spinner("Thinking..."):
            answer = generate_answer(question, results, st.session_state.messages[:-1])

        sources = format_sources(results)
        if sources:
            answer = f"{answer}\n\n**Sources**\n{sources}"

    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
