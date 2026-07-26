# Resume Chatbot

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## Overview

Resume Chatbot is a conversational AI application that allows you to upload any PDF resume
and ask natural language questions about its contents. Powered by LangChain's retrieval-augmented
generation (RAG) pipeline, the chatbot retrieves relevant sections from the resume and generates
accurate, grounded answers — without hallucinating details that aren't there.

### Key features

- 📄 **PDF ingestion** — upload any resume and have it indexed in seconds
- 💬 **Conversational Q&A** — ask follow-up questions with full chat history
- 🔍 **RAG pipeline** — answers are grounded strictly in the resume content
- 🔌 **Provider-agnostic LLM** — switch between OpenAI, Anthropic, or Ollama via `.env`
- 🧩 **Modular architecture** — clean separation of loaders, splitters, vector store, chains, and services
- 🖥️ **Gradio UI** — simple browser-based interface for upload and chat
- 🧪 **CLI test harness** — `labs/app.py` for testing without launching the UI

### Example questions you can ask

- *Summarise this resume in 3 bullet points*
- *What are this candidate's core technical skills?*
- *How many years of experience does this person have?*
- *Which companies has this candidate worked at?*
- *What is the highest qualification listed?*

---

## Project structure

```
resume-chatbot/
├── app/
│   ├── providers/
│   │   ├── llm_provider.py              # LLMProvider
│   │   └── embedding_provider.py        # EmbeddingProvider
│   ├── loaders/
│   │   └── document_loader.py           # DocumentLoader
│   ├── splitters/
│   │   └── text_splitter.py             # TextSplitter
│   ├── repositories/
│   │   └── vector_store_repository.py   # VectorStoreRepository
│   ├── chains/
│   │   └── conversation_chain_builder.py  # ConversationChainBuilder
│   └── services/
│       ├── resume_service.py            # ResumeService
│       └── chat_service.py              # ChatService
├── ui/
│   └── gradio_app.py                    # Gradio UI
├── labs/
│   └── app.py                           # CLI test harness
├── config.py                            # Centralised settings
├── requirements.txt
└── .env.example
```

---

## Setup

### 1. Clone the repository and create a virtual environment

```bash
git clone https://github.com/your-username/resume-chatbot.git
cd resume-chatbot
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your API key and preferred settings
```

---

## Running

### Gradio UI

```bash
python ui/gradio_app.py
```

Opens at http://localhost:7860

### CLI test harness (labs)

```bash
python labs/app.py path/to/resume.pdf
```

Starts a REPL loop. Type `clear` to reset history, `exit` to quit.

---

## Configuration

All settings live in `config.py` and are driven by `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. Your OpenAI API key. |
| `LLM_MODEL_PROVIDER` | `openai` | LLM provider (`openai`, `anthropic`, `ollama`). |
| `LLM_MODEL_NAME` | `gpt-3.5-turbo` | LLM model name. |
| `LLM_TEMPERATURE` | `0.0` | Lower = more deterministic answers. |
| `EMBEDDING_MODEL_NAME` | `text-embedding-ada-002` | Embedding model. |
| `CHUNK_SIZE` | `1000` | Max characters per text chunk. |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks. |
| `VECTOR_STORE_BACKEND` | `faiss` | Vector store backend: `faiss` or `chroma`. |
| `RETRIEVER_K` | `4` | Number of chunks retrieved per query. |
| `MAX_HISTORY_MESSAGES` | `10` | Sliding window size for conversation memory. |

---

## Swapping the LLM or embeddings

The `LLMProvider` uses LangChain's `init_chat_model` factory, so switching providers
requires only a `.env` change — no code changes needed.

```bash
# Switch to Anthropic
LLM_MODEL_PROVIDER=anthropic
LLM_MODEL_NAME=claude-3-5-sonnet-20241022

# Switch to local Ollama
LLM_MODEL_PROVIDER=ollama
LLM_MODEL_NAME=llama3
```

Make sure the corresponding provider package is installed:

```bash
pip install langchain-anthropic   # for Anthropic
pip install langchain-ollama      # for Ollama
```

To switch to **HuggingFace embeddings**, replace `EmbeddingProvider.get_embeddings()`
with `HuggingFaceEmbeddings(model_name="...")`. No other files need to change.