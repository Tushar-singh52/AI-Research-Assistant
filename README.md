# AI Research Paper Assistant

A full-stack, grounded RAG (Retrieval-Augmented Generation) application for chatting with, summarizing, and comparing research papers — with **hybrid search (BM25 + dense embeddings + Reciprocal Rank Fusion)**, **SQLite persistence**, **multi-turn conversation memory**, and **page-level citation traceability**.

Runs **100% free and locally** using Ollama (`llama3.2`) and CPU-only local embeddings (`LocalHashingEmbeddings`), with optional support for OpenAI and Google Gemini.

---

## System Architecture

```mermaid
flowchart LR
    U[User] --> FE["Next.js 14 Frontend<br/>(TypeScript, Tailwind)"]
    FE -->|REST JSON| API["FastAPI Backend<br/>(app/main.py)"]

    API --> ING["Ingestion Pipeline<br/>PyMuPDF -> Page-Aware Chunker"]
    ING --> DB[("SQLite Registry<br/>papers.db")]
    ING --> VS[("NumPy Vector Store<br/>vectors.npz + docs.json")]

    API --> AG["Research Agent<br/>(Intent Router + Multi-Turn Memory)"]
    AG --> RET["Hybrid Retriever<br/>Dense Cosine + BM25 + RRF + Phrase Boost"]
    VS <--> RET

    RET --> PROMPT["Grounded Prompt Templates<br/>(Anti-Hallucination Rules)"]
    PROMPT --> LLM["LLM Service<br/>Ollama (llama3.2) | OpenAI | Gemini"]
    LLM --> RES["Answer + Page-Level Citations + Latency"]
```

---

## Tech Stack & Engineering Highlights

| Layer | Technology | Details |
|---|---|---|
| **Frontend** | Next.js 14, React, TypeScript, Tailwind CSS | Paper Library, Multi-turn Chat, 12 Summary Modes, Comparison Table, Citations |
| **Backend API** | FastAPI, Pydantic v2, Uvicorn | Modular routers (`papers`, `chat`, `summary`, `citation`), startup auto-ingestion |
| **Persistence** | SQLite (`app/data/papers.db`) | Thread-safe metadata persistence across restarts |
| **PDF & Chunking** | PyMuPDF (`fitz`) + Recursive Splitter | Page-aware splitting preserving exact 1-indexed page numbers |
| **Retrieval** | Hybrid Search (Dense + BM25 + RRF) | Combines 768-dim feature-hashed/Gemini vectors, BM25 lexical scoring, RRF, and exact-phrase boost |
| **LLM Providers** | Ollama (`llama3.2`, default), OpenAI, Gemini | Configurable via `.env`; zero API cost in default local mode |
| **Testing & Eval** | `unittest` + `eval/run_eval.py` | Automated unit/API tests + repeatable retrieval quality & latency benchmark |

---

## Retrieval Benchmark

Measured on `Paizy_Concept.pdf` (`top_k = 5`, 5 benchmark queries) via `backend/eval/run_eval.py`:

| Retrieval Mode | Hit Rate @ 5 | MRR @ 5 | Avg Retrieval Latency |
|---|---|---|---|
| Dense-only | 1.00 | 0.7333 | 2.78 ms |
| **Hybrid (BM25 + Dense + RRF)** | **1.00** | **1.0000** | **4.34 ms** |

---

## Quick Start (100% Free & Local)

### 1. Prerequisites
- Python 3.10+
- Node.js 18+
- [Ollama](https://ollama.com) with `llama3.2` pulled:
  ```bash
  ollama pull llama3.2
  ```

### 2. Backend
```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Any PDFs placed in `backend/app/data/uploads/` are automatically ingested on startup and persisted in SQLite.

### 3. Frontend
```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev
```

Open **http://localhost:3000** (API docs at **http://localhost:8000/docs**).

**Prefer a hosted LLM?** Set `LLM_PROVIDER=gemini` (with `GEMINI_API_KEY`) or `LLM_PROVIDER=openai` (with `OPENAI_API_KEY`) in `backend/.env`.

---

## Running Tests & Benchmarks

From `backend/`:
```bash
# Unit & API integration tests (mocked LLM)
python -m unittest discover -s tests -v

# Retrieval benchmark (Dense vs Hybrid BM25+RRF)
python -m eval.run_eval
```

---

## Project Structure

```
AI-Research-Assistant/
├── backend/
│   ├── app/
│   │   ├── agents/          # Intent routing (chat / summary / compare / citation)
│   │   ├── core/            # Config & logging
│   │   ├── models/          # Pydantic schemas
│   │   ├── prompts/         # Grounded prompt templates
│   │   ├── routers/         # FastAPI endpoints (papers, chat, summary, citation)
│   │   └── services/        # PDF parser, chunker, hybrid vector store, SQLite registry, LLM
│   ├── eval/                # Retrieval benchmark (run_eval.py + results.json)
│   ├── tests/               # Unit & integration test suite
│   └── requirements.txt
├── frontend/
│   ├── app/                 # Next.js App Router pages & styles
│   ├── components/          # Library, Chat, Summary, Comparison, Upload, Sources UI
│   └── lib/                 # Typed API client & interfaces
├── docker-compose.yml
├── DEPLOYMENT.md
└── README.md
```

## License

MIT
