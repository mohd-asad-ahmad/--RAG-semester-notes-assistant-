# Semester Notes Assistant (RAG)

A beginner-friendly **Retrieval Augmented Generation (RAG)** mini project that:

- Lets you **upload a PDF** of your semester notes
- Builds a **local vector index** (SentenceTransformers + FAISS)
- Retrieves the **most relevant chunks**
- Uses a **local Ollama LLM** to generate an answer **only from the retrieved notes**

If the answer is not in your notes, it responds with:

> This information was not found in the uploaded notes.

---

## Project structure

```
semester_notes_assistant/
  app.py
  backend.py
  requirements.txt
  .env.example
  README.md
```

---

## Setup (Windows-friendly)

### 1) Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Start Ollama (local LLM)

Install Ollama, then start it and pull a model:

```bash
ollama serve
ollama pull phi3
```

If `phi3` is not available on your machine, the backend automatically falls back to `mistral` (you may need `ollama pull mistral`).

### 4) Configure environment (optional)

Copy `.env.example` to `.env` (optional):

```bash
copy .env.example .env
```

---

## Run

From inside the `semester_notes_assistant/` folder:

### 1) Start the backend API

```bash
python -m uvicorn backend:app --reload --port 8000
```

### 2) Start the Streamlit frontend

```bash
python -m streamlit run app.py
```

---

## Notes / Troubleshooting

- **First run is slower**: the local embeddings model downloads once (default: `all-MiniLM-L6-v2`).
- **Scanned PDFs**: if your PDF is made of images, text extraction may be empty. The app will warn you.
  - Fix by running OCR (e.g., “OCR PDF” tools) and upload the searchable PDF.
- **Ollama not running**: if you see “Please start Ollama first”, run `ollama serve` and try again.

