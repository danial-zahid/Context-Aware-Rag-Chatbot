# 🤖 RAG Document Chatbot

A **production-style**, **beginner-friendly** conversational chatbot that answers questions from your own PDF documents using **Retrieval-Augmented Generation (RAG)**.

Built with **LangChain**, **FAISS**, **Ollama**, and **Streamlit**.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Folder Structure](#folder-structure)
4. [Tech Stack](#tech-stack)
5. [Installation Guide](#installation-guide)
6. [Ollama Setup](#ollama-setup)
7. [Running the App](#running-the-app)
8. [Example Usage](#example-usage)
9. [Troubleshooting](#troubleshooting)
10. [Git Workflow](#git-workflow)
11. [Future Improvements](#future-improvements)

---

## 🎯 Project Overview

This chatbot uses **RAG (Retrieval-Augmented Generation)** — a technique that:

1. Loads your PDF documents
2. Splits them into searchable chunks
3. Stores chunks as vector embeddings in FAISS
4. When you ask a question, retrieves the most relevant chunks
5. Sends those chunks + your question to a local LLM (Ollama)
6. Returns an answer **grounded in your documents** — no hallucinations!

---

## ✨ Features

- 📄 **PDF Question Answering** — Upload any PDF and ask questions about it
- 🧠 **Context-Aware** — Remembers previous questions in the conversation
- 🔍 **RAG Architecture** — Answers only from your documents, not from imagination
- ⚡ **Local LLM** — Runs entirely on your machine via Ollama (no API keys!)
- 💾 **Persistent Vector DB** — FAISS index saved to disk, rebuilt only when needed
- 🎨 **Premium Dark UI** — Modern Streamlit interface with glassmorphism design
- 🛡️ **Error Handling** — Friendly messages for all failure scenarios
- 🔄 **Fallback Models** — Tries mistral → llama3 → gemma automatically

---

## 📁 Folder Structure

```
rag-chatbot/
│
├── app.py                  ← Main Streamlit app (entry point)
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
├── .gitignore              ← Files excluded from git
│
├── documents/              ← Put your PDF files here
│   └── sample.pdf
│
├── vectorstore/            ← FAISS index (auto-generated, gitignored)
│
├── chatbot/                ← Core RAG modules
│   ├── __init__.py
│   ├── loader.py           ← Load PDFs with PyPDFLoader
│   ├── splitter.py         ← Split text into chunks
│   ├── embeddings.py       ← HuggingFace embeddings
│   ├── vectordb.py         ← FAISS vector store operations
│   ├── retriever.py        ← Similarity search retrieval
│   ├── memory.py           ← Conversation history management
│   ├── llm.py              ← Ollama LLM connection
│   ├── prompt.py           ← RAG prompt templates
│   └── chain.py            ← Complete RAG pipeline
│
└── utils/
    ├── __init__.py
    └── helpers.py          ← Logging, path utilities
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain |
| LLM | Ollama (mistral / llama3 / gemma) |
| Embeddings | HuggingFace all-MiniLM-L6-v2 |
| Vector DB | FAISS (CPU) |
| PDF Loading | PyPDFLoader |
| UI | Streamlit |
| Language | Python 3.11+ |

---

## 🚀 Installation Guide

### Step 1: Clone or Download the Project

```bash
git clone <your-repo-url>
cd rag-chatbot
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv
```

**Activate it:**

- **Windows:**
  ```bash
  venv\Scripts\activate
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

You should see `(venv)` in your terminal prompt.

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ First install takes a few minutes. The HuggingFace model (~80MB) is downloaded automatically on first use.

---

## 🦙 Ollama Setup

Ollama runs LLMs locally on your machine. No internet or API keys needed for inference.

### Install Ollama

- **Windows / macOS:** Download from [https://ollama.ai](https://ollama.ai)
- **Linux:**
  ```bash
  curl -fsSL https://ollama.ai/install.sh | sh
  ```

### Pull the Mistral Model

```bash
ollama pull mistral
```

> This downloads the mistral model (~4GB). Do this once — it's cached locally.

**Alternative models:**

```bash
ollama pull llama3   # Meta's LLaMA 3
ollama pull gemma    # Google's Gemma
```

### Verify Ollama is Running

```bash
ollama run mistral
# Type 'hello' to test, then Ctrl+C to exit
```

Ollama runs as a background service on `http://localhost:11434`.

---

## 📄 Adding Your PDFs

1. Place your PDF files in the `documents/` folder:
   ```
   documents/
   ├── my_research_paper.pdf
   ├── company_handbook.pdf
   └── product_manual.pdf
   ```

2. Run the app — it will automatically detect and index all PDFs.

---

## ▶️ Running the App

```bash
streamlit run app.py
```

The app opens at: **http://localhost:8501**

**First-time startup:**
1. Open the app in your browser
2. Click **🚀 Initialize System** in the sidebar
3. Wait for PDFs to be indexed (first time only — saved for next runs)
4. Start chatting!

---

## 💬 Example Usage

**Sample Questions** (for a machine learning PDF):

```
"What is supervised learning?"
"What algorithms are described in the document?"
"Tell me more about neural networks."     ← follow-up works!
"What are the limitations mentioned?"
```

**When the answer isn't in your documents:**
```
User: "What is the population of France?"
Bot: "I could not find that information in the documents."
```

---

## 🐛 Troubleshooting

### ❌ "No PDF files found"
- Make sure PDFs are placed in the `documents/` folder
- Check the file extension is `.pdf` (lowercase)

### ❌ "Could not connect to Ollama"
- Open the Ollama desktop app OR run `ollama serve` in a terminal
- Make sure Ollama is running on port 11434
- Pull a model first: `ollama pull mistral`

### ❌ "Failed to load embedding model"
- Check your internet connection (model downloads once on first use)
- Make sure `sentence-transformers` is installed: `pip install sentence-transformers`

### ❌ FAISS loading error
- Delete the `vectorstore/` folder and reinitialize the system
- This forces a fresh rebuild of the vector index

### ❌ Slow responses
- Ollama runs on CPU by default — responses take 10–30 seconds
- Use a smaller model: `ollama pull gemma:2b`
- GPU acceleration: Ollama auto-detects NVIDIA/AMD GPUs

### ❌ Import errors
- Make sure your virtual environment is activated: `venv\Scripts\activate`
- Reinstall dependencies: `pip install -r requirements.txt`

---

## 🔀 Git Workflow

### Initialize Repository (done once)
```bash
git init
git add .
git commit -m "Initialize project structure"
```

### Phase Commits
```bash
# After each phase:
git add .
git commit -m "Add PDF loading functionality"
git commit -m "Implement text chunking"
git commit -m "Add FAISS vector database"
git commit -m "Integrate Ollama LLM"
git commit -m "Implement conversation memory"
git commit -m "Create Streamlit UI"
git commit -m "Add error handling"
git commit -m "Finalize RAG chatbot"
```

### View Commit History
```bash
git log --oneline
```

### Push to GitHub
```bash
git remote add origin https://github.com/yourusername/rag-chatbot.git
git branch -M main
git push -u origin main
```

---

## 🔮 Future Improvements

| Feature | Description |
|---------|------------|
| 🌐 **Multi-language** | Support non-English PDFs |
| 📤 **PDF Upload UI** | Upload PDFs directly from the browser |
| 🔑 **OpenAI Support** | Add OpenAI/Anthropic as alternative LLMs |
| 📊 **Source Citations** | Show which document/page the answer came from |
| 🗂️ **Multi-collection** | Separate vector stores per project/topic |
| 🔐 **Authentication** | User login and private document collections |
| 📈 **Usage Analytics** | Track questions and response quality |
| 🐳 **Docker** | Containerize for easy deployment |
| ☁️ **Cloud Deploy** | Deploy to Streamlit Cloud or HuggingFace Spaces |

---

## 📝 License

MIT License — Free to use, modify, and distribute.

---

*Built with ❤️ using LangChain, FAISS, Ollama, and Streamlit*
