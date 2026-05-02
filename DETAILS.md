# Semester Notes Assistant 

A beginner-friendly **RAG (Retrieval Augmented Generation)** project that allows users to upload semester notes in PDF format and ask questions based only on those notes.

The system reads the uploaded PDF, converts it into searchable chunks, retrieves relevant content, and uses a local AI model through **Ollama** to generate answers.

---

#  Features

* Upload semester notes PDF
* Automatic text extraction from PDF
* Smart chunking of notes
* Vector search using FAISS
* Local AI answering with Ollama
* Answers based only on uploaded notes
* Privacy-friendly (runs locally)
* Clean Streamlit interface

---

#  How RAG Works in This Project

## Step 1: Upload Notes

User uploads a PDF file containing semester notes.

## Step 2: Text Extraction

PDF text is extracted using document loaders.

## Step 3: Chunking

Large text is divided into smaller meaningful chunks.

## Step 4: Embeddings

Each chunk is converted into vectors using embedding models.

## Step 5: Vector Database

Vectors are stored in **FAISS** for similarity search.

## Step 6: Retrieval

When user asks a question, most relevant chunks are retrieved.

## Step 7: Generation

Retrieved chunks are passed to local LLM via **Ollama** to generate final answer.

---

#  Technologies Used

## Frontend

* Python
* Streamlit

## Backend

* FastAPI
* Uvicorn

## AI / RAG Stack

* LangChain
* FAISS
* Sentence Transformers Embeddings
* Ollama
* Local LLM Model (Phi3 / Gemma / Mistral)

## File Handling

* PyPDF Loader
* Python dotenv

---

# Project Structure

```text
semester_notes_assistant/
│── app.py                 # Streamlit frontend
│── backend.py             # FastAPI backend
│── requirements.txt       # Python dependencies
│── .env.example          # Environment config sample
│── README.md             # Project documentation
│── .cache/              # Temporary processed files
```

---

# ⚙️ Installation & Run

## 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

## 2. Install Ollama

Download and install Ollama.

## 3. Pull AI model

```bash
ollama pull phi3
```

or

```bash
ollama pull gemma:2b
```

---

# Run Backend

```bash
python -m uvicorn backend:app --reload --port 8000
```

---

# Run Frontend

```bash
python -m streamlit run app.py
```

---

# Usage

1. Open frontend in browser
2. Upload semester notes PDF
3. Wait for indexing
4. Ask questions from notes
5. Get AI-generated answers

---

# Example Questions

* What is Normalization in DBMS?
* Explain ACID properties.
* What is Fragmentation?
* Define Concurrency Control.

---

# Advantages

* No paid API needed
* Offline capable
* Private data remains local
* Fast retrieval from notes
* Useful for students

---

# Future Improvements

* Handwritten OCR support
* Multiple PDFs upload
* Chat history
* Better UI design
* Voice input
* Export notes summary

---

# Author

Developed as a mini RAG academic project for internship submission.

---
