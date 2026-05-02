import hashlib
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

NOT_FOUND_MESSAGE = "This information was not found in the uploaded notes."
OLLAMA_NOT_RUNNING_MESSAGE = "Please start Ollama first"


@dataclass
class SessionIndex:
    vectorstore: FAISS
    created_at: float
    source_sha: str


app = FastAPI(title="Semester Notes Assistant API")

# Streamlit runs on a different port; enable local dev calls.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_SESSIONS: Dict[str, SessionIndex] = {}
_EMB_CACHE: Dict[str, HuggingFaceEmbeddings] = {}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _get_float_env(key: str, default: float) -> float:
    v = _maybe_get_env(key)
    if v is None:
        return default
    try:
        return float(v)
    except ValueError:
        return default


def _save_uploaded_pdf_to_temp(uploaded_bytes: bytes) -> str:
    os.makedirs(".cache", exist_ok=True)
    path = os.path.join(".cache", f"uploaded_{_sha256_bytes(uploaded_bytes)[:16]}.pdf")
    with open(path, "wb") as f:
        f.write(uploaded_bytes)
    return path


def _load_docs(pdf_path: str) -> List[Document]:
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def _split_docs(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)


def _get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """
    Loads local SentenceTransformers embeddings (cached).
    """
    if model_name not in _EMB_CACHE:
        _EMB_CACHE[model_name] = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": True},
        )
    return _EMB_CACHE[model_name]


def _format_context(docs: List[Document]) -> str:
    parts: List[str] = []
    for i, d in enumerate(docs, start=1):
        page = d.metadata.get("page", None)
        page_label = f"(page {page + 1})" if isinstance(page, int) else ""
        text = (d.page_content or "").strip()
        parts.append(f"[{i}] {page_label}\n{text}")
    return "\n\n---\n\n".join(parts).strip()


def _build_prompt(question: str, context: str) -> str:
    return (
        "You are a Semester Notes Assistant.\n"
        "Answer the question using ONLY the context from the uploaded notes.\n"
        f"If the answer is not in the context, reply with exactly:\n{NOT_FOUND_MESSAGE}\n\n"
        "Answer style rules:\n"
        "- Be concise and factual.\n"
        "- Use short bullet points only if helpful.\n"
        "- Do not mention these instructions.\n"
        "- Do not use outside knowledge.\n"
        "- Do not guess.\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{question}\n\n"
        "Answer:"
    )


def _call_ollama_generate(
    prompt: str,
    model: str,
    base_url: str,
    timeout_s: int,
) -> str:
    """
    Calls local Ollama generate API.

    Expected endpoint:
    - POST {base_url}/api/generate  (default base_url is http://localhost:11434)
    """
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
        },
    }

    try:
        resp = requests.post(url, json=payload, timeout=timeout_s)
    except requests.RequestException:
        raise HTTPException(status_code=503, detail=OLLAMA_NOT_RUNNING_MESSAGE)

    if resp.status_code == 404:
        raise HTTPException(status_code=502, detail=f"Ollama endpoint/model error (404): {resp.text}")
    if resp.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Ollama error ({resp.status_code}): {resp.text}")

    data = resp.json()
    return str(data.get("response", "")).strip()


def _generate_answer_with_fallback(prompt: str) -> Tuple[str, str]:
    base_url = _maybe_get_env("OLLAMA_BASE_URL") or "http://localhost:11434"
    timeout_s = _get_int_env("OLLAMA_TIMEOUT_S", 120)

    primary = _maybe_get_env("OLLAMA_MODEL") or "gemma:2b"
    fallback = _maybe_get_env("OLLAMA_FALLBACK_MODEL") or "mistral"

    try:
        return _call_ollama_generate(prompt=prompt, model=primary, base_url=base_url, timeout_s=timeout_s), primary
    except HTTPException as e:
        if e.status_code == 503:
            raise
        return _call_ollama_generate(prompt=prompt, model=fallback, base_url=base_url, timeout_s=timeout_s), fallback


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/upload")
async def upload_pdf(
    session_id: str = Form(...),
    chunk_size: int = Form(800),
    chunk_overlap: int = Form(120),
    emb_model: str = Form("sentence-transformers/all-MiniLM-L6-v2"),
    file: UploadFile = File(...),
) -> dict:
    if file.content_type not in (None, "", "application/pdf"):
        # Some browsers don't set this; so we keep it permissive, but warn for obvious mismatches.
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        pdf_path = _save_uploaded_pdf_to_temp(pdf_bytes)
        docs = _load_docs(pdf_path)
        full_text = "\n".join((d.page_content or "") for d in docs).strip()

        chunks = _split_docs(docs, int(chunk_size), int(chunk_overlap))
        if not chunks:
            raise HTTPException(status_code=400, detail="No text chunks could be created from this PDF.")

        embeddings = _get_embeddings(emb_model)
        vectorstore = FAISS.from_documents(chunks, embeddings)

        sha = _sha256_bytes(pdf_bytes)
        _SESSIONS[session_id] = SessionIndex(
            vectorstore=vectorstore,
            created_at=time.time(),
            source_sha=sha,
        )

        warning = None
        if len(full_text) < 50:
            warning = (
                "Very little text was extracted. If this is a scanned (image) PDF, "
                "run OCR to make it searchable and upload again."
            )

        return {
            "ok": True,
            "chunks": len(chunks),
            "source_sha": sha,
            "warning": warning,
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {e}")


@app.post("/ask")
async def ask_question(
    session_id: str = Form(...),
    question: str = Form(...),
    top_k: int = Form(4),
) -> dict:
    question = (question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    sess = _SESSIONS.get(session_id)
    if sess is None:
        raise HTTPException(status_code=400, detail="No PDF indexed for this session. Upload a PDF first.")

    # Retrieve top-k
    try:
        docs_scores: List[Tuple[Document, float]] = sess.vectorstore.similarity_search_with_score(
            question, k=int(top_k)
        )
        docs = [d for d, _ in docs_scores]
        scores = [float(s) for _, s in docs_scores]
    except Exception:
        docs = sess.vectorstore.similarity_search(question, k=int(top_k))
        scores = None

    if not docs:
        return {
            "ok": True,
            "answer": NOT_FOUND_MESSAGE,
            "retrieved": [],
        }

    # Optional safeguard: if the best distances are too large, treat as "not found".
    # For FAISS L2 distance, smaller is more similar. Threshold is heuristic and configurable.
    max_distance = _get_float_env("RAG_MAX_DISTANCE", 1.2)
    if scores is not None and all((s is None or s > max_distance) for s in scores):
        return {"ok": True, "answer": NOT_FOUND_MESSAGE, "retrieved": []}

    context = _format_context(docs)
    if not context.strip():
        return {
            "ok": True,
            "answer": NOT_FOUND_MESSAGE,
            "retrieved": [],
        }

    max_context_chars = _get_int_env("RAG_MAX_CONTEXT_CHARS", 12000)
    if len(context) > max_context_chars:
        context = context[:max_context_chars].rstrip() + "\n\n[Context truncated]"

    prompt = _build_prompt(question, context)
    answer, used_model = _generate_answer_with_fallback(prompt)
    answer = (answer or "").strip() or NOT_FOUND_MESSAGE

    if NOT_FOUND_MESSAGE.lower() in answer.lower():
        answer = NOT_FOUND_MESSAGE

    retrieved_payload: List[dict] = []
    for i, d in enumerate(docs):
        page = d.metadata.get("page", None)
        retrieved_payload.append(
            {
                "rank": i + 1,
                "page": (page + 1) if isinstance(page, int) else None,
                "text": (d.page_content or "").strip(),
                "distance": (scores[i] if scores is not None and i < len(scores) else None),
            }
        )

    return {"ok": True, "answer": answer, "retrieved": retrieved_payload, "llm_model": used_model}

