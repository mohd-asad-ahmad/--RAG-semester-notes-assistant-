import os
import uuid
from typing import Optional

import requests
import streamlit as st
from dotenv import load_dotenv


NOT_FOUND_MESSAGE = "This information was not found in the uploaded notes."
OLLAMA_NOT_RUNNING_MESSAGE = "Please start Ollama first"


def _maybe_get_env(key: str) -> Optional[str]:
    v = os.getenv(key)
    if v is None:
        return None
    v = v.strip()
    return v or None


def _get_int_env(key: str, default: int) -> int:
    v = _maybe_get_env(key)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default


def main() -> None:
    load_dotenv()

    st.set_page_config(
        page_title="Semester Notes Assistant",
        page_icon="📚",
        layout="wide",
    )

    st.title("Semester Notes Assistant")
    st.caption("Upload a PDF of your notes. Answers are generated strictly from your uploaded notes using local Ollama.")

    with st.sidebar:
        st.subheader("Backend")
        backend_url = st.text_input(
            "API base URL",
            value=_maybe_get_env("BACKEND_URL") or "http://127.0.0.1:8000",
            help="Start backend with: python -m uvicorn backend:app --reload --port 8000",
        )

        st.divider()
        st.subheader("Index settings")
        chunk_size = st.number_input(
            "Chunk size",
            min_value=200,
            max_value=2000,
            value=_get_int_env("CHUNK_SIZE", 800),
            step=50,
            help="Bigger chunks keep more context but may retrieve less precisely.",
        )
        chunk_overlap = st.number_input(
            "Chunk overlap",
            min_value=0,
            max_value=500,
            value=_get_int_env("CHUNK_OVERLAP", 120),
            step=10,
            help="Overlap helps keep sentences intact across chunk boundaries.",
        )
        top_k = st.number_input(
            "Top-k retrieval",
            min_value=1,
            max_value=10,
            value=_get_int_env("TOP_K", 4),
            step=1,
            help="How many chunks to retrieve as evidence.",
        )

        emb_model = st.text_input(
            "SentenceTransformers model",
            value=_maybe_get_env("EMB_MODEL") or "sentence-transformers/all-MiniLM-L6-v2",
            help="Local embeddings model downloaded on first run.",
        )

        st.divider()
        st.subheader("Local LLM (Ollama)")
        st.write("Default model: **phi3** (fallback: **mistral**)")
        st.caption("If you see an error, run `ollama serve` and `ollama pull phi3`.")

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.subheader("1) Upload PDF")
        uploaded = st.file_uploader("Choose a PDF file", type=["pdf"], label_visibility="collapsed")

        if "session_id" not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())
        if "index_key" not in st.session_state:
            st.session_state.index_key = None
        if "index_info" not in st.session_state:
            st.session_state.index_info = None

        build_disabled = uploaded is None
        build = st.button("Build / Rebuild index", type="primary", disabled=build_disabled)

        if build:
            if uploaded is None:
                st.error("Please upload a PDF first.")
            else:
                pdf_bytes = uploaded.getvalue()
                if not pdf_bytes:
                    st.error("Uploaded file is empty.")
                    return

                new_index_key = f"{uploaded.name}:{len(pdf_bytes)}:{int(chunk_size)}:{int(chunk_overlap)}:{emb_model.strip()}"
                with st.spinner("Uploading PDF and building the search index..."):
                    try:
                        resp = requests.post(
                            f"{backend_url.rstrip('/')}/upload",
                            data={
                                "session_id": st.session_state.session_id,
                                "chunk_size": int(chunk_size),
                                "chunk_overlap": int(chunk_overlap),
                                "emb_model": emb_model.strip(),
                            },
                            files={"file": (uploaded.name, pdf_bytes, "application/pdf")},
                            timeout=180,
                        )
                        if resp.status_code >= 400:
                            st.error(f"Backend error ({resp.status_code}): {resp.text}")
                            return
                        data = resp.json()
                        st.session_state.index_key = new_index_key
                        st.session_state.index_info = data
                        if data.get("warning"):
                            st.warning(str(data["warning"]))
                        st.success(f"Index ready. Created {data.get('chunks')} chunks.")
                    except requests.RequestException as e:
                        st.error(f"Could not reach backend at {backend_url}. Error: {e}")
                        return

        if st.session_state.index_info:
            info = st.session_state.index_info
            st.info(
                f"Indexed chunks: **{info.get('chunks')}**"
                + (f" | Source: **{uploaded.name}**" if uploaded is not None else "")
            )

    with right:
        st.subheader("2) Ask a question")
        question = st.text_area(
            "Question",
            placeholder="Example: What is the difference between TCP and UDP?",
            height=90,
            label_visibility="collapsed",
        )

        can_ask = bool(question.strip()) and bool(st.session_state.index_info)
        ask = st.button("Get answer", type="primary", disabled=not can_ask)

        if not st.session_state.index_info:
            st.warning("Upload and build the index first.")

        if ask:
            if not st.session_state.index_info:
                st.error("Please upload a PDF and build the index first.")
                return

            question = question.strip()
            with st.spinner("Searching your notes and generating an answer..."):
                try:
                    resp = requests.post(
                        f"{backend_url.rstrip('/')}/ask",
                        data={
                            "session_id": st.session_state.session_id,
                            "question": question,
                            "top_k": int(top_k),
                        },
                        timeout=180,
                    )
                    if resp.status_code >= 400:
                        # Show friendly message for Ollama not running.
                        try:
                            detail = resp.json().get("detail")
                        except Exception:
                            detail = None
                        if detail == OLLAMA_NOT_RUNNING_MESSAGE:
                            st.error(OLLAMA_NOT_RUNNING_MESSAGE)
                            st.caption("Start Ollama, then try again.")
                            return
                        st.error(f"Backend error ({resp.status_code}): {resp.text}")
                        return

                    data = resp.json()
                    answer = (data.get("answer") or "").strip() or NOT_FOUND_MESSAGE
                    retrieved = data.get("retrieved") or []
                    used_model = data.get("llm_model")
                except requests.RequestException as e:
                    st.error(f"Could not reach backend at {backend_url}. Error: {e}")
                    return

            st.subheader("Answer")
            st.write(answer)
            if used_model:
                st.caption(f"Generated by local Ollama model: `{used_model}`")

            with st.expander("Retrieved chunks (evidence)"):
                if not retrieved:
                    st.write("No chunks were retrieved.")
                for item in retrieved:
                    rank = item.get("rank", "?")
                    page = item.get("page")
                    dist = item.get("distance")
                    page_label = f"Page {page}" if page else "Page ?"
                    score_label = f" | distance: {dist:.4f}" if isinstance(dist, (int, float)) else ""
                    st.markdown(f"**Chunk {rank}** ({page_label}{score_label})")
                    st.write((item.get("text") or "").strip())
                    st.divider()

    with st.sidebar:
        st.caption("Tip: Rebuild the index if you change chunking/embedding settings.")


if __name__ == "__main__":
    main()
