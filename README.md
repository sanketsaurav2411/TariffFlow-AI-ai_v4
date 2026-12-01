# TariffFlow AI Engine v4 (`aiml_capstone-ai_v4`)

Standalone FastAPI service for **Hierarchical Customs RAG v0.80** and **Stateful Customs Agent V1.7** under the Indian ITC-HS 2022 schedule. Designed to run as an independent GitHub repository alongside the main **TariffFlow AI** orchestrator (which hosts the ChromaDB v0.80 vector store).

---

## Features

- **Hierarchical RAG v0.80**: Queries 3 ChromaDB collections (`itc_document_chunks`, `itc_gris`, `itc_rulings`) using `BAAI/bge-m3` (`1024`-dim) via ONNX Runtime INT8 (with SentenceTransformer fallback).
- **Stateful Agent V1.7**: Zero-trust security & domain firewall, SQLite multi-turn memory (`./data/chat_sessions.sqlite`), multimodal PDF/image invoice parsing, Indian Customs duty/landed-cost calculator, and live customs web search (`ddgs`).
- **Structured Observability**: Request-ID correlated trace logs across ChromaDB, ONNX embedder, and Gemini calls.

---

## Prerequisites

- Python `3.11` – `3.13`
- Running **ChromaDB v0.80** server at `http://127.0.0.1:8000` (provided by the main `TariffFlow_AI` orchestrator repo in `02_processed_data/chroma_db_m3_8_v0.80`)
- Google **Gemini API Key** from [Google AI Studio](https://aistudio.google.com/apikey)

---

## Local Setup

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS / Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   # Windows: copy .env.example .env
   # macOS / Linux: cp .env.example .env
   ```
   Edit `.env` and set your Gemini API key:
   ```env
   GEMINI_API_KEY=your-actual-gemini-api-key
   VECTOR_DB_BASE_URL=http://127.0.0.1:8000
   ```

4. **Ensure ChromaDB v0.80 is running** (from the main `TariffFlow_AI` orchestrator repo):
   ```bash
   cd ../02_processed_data
   chroma run --path chroma_db_m3_8_v0.80 --host 127.0.0.1 --port 8000
   ```

5. **Start the AI Engine server**
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8001 --reload
   ```

---

## API Endpoints

- `GET /api/v1/health` — Service status, ONNX BGE-M3 readiness, and ChromaDB collection counts
- `POST /api/v1/query` — Run Hierarchical RAG (`mode="rag"`) or Stateful Agent (`mode="agent"`)
  ```bash
  curl -X POST http://localhost:8001/api/v1/query \
    -H "Content-Type: application/json" \
    -d '{"query": "Classify stainless steel ball valves for industrial pipelines", "mode": "agent", "conversation_id": "demo-1"}'
  ```
- `GET /api/v1/sessions/{conversation_id}` — Inspect stored agent session profile and messages
- `DELETE /api/v1/sessions/{conversation_id}` — Clear a conversation session from SQLite

---

## Project Structure

```text
aiml_capstone-ai_v4/
├── app/
│   ├── api/routes.py               # FastAPI endpoints (/health, /query, /sessions)
│   ├── core/
│   │   ├── errors.py
│   │   └── trace.py                # Secret-masking wiretrace logger
│   ├── services/
│   │   ├── agent_service.py        # Stateful Agent V1.7 orchestrator & SQLite store
│   │   ├── agent_tools.py          # Security gate, invoice parser, duty calculator, web search
│   │   ├── answer_generator.py     # Gemini 3.5 Flash Lite / Flash client & fallback
│   │   ├── embedder.py             # BGE-M3 ONNX Runtime INT8 + SentenceTransformer fallback
│   │   ├── rag_service.py          # Hierarchical RAG v0.80 4-step pipeline
│   │   └── vector_db_client.py     # ChromaDB HTTP client
│   ├── config.py                   # Loads local .env (with optional orchestrator fallback)
│   ├── main.py
│   └── schemas.py
├── content/docs/itc_hs_2022.pdf    # ITC-HS 2022 reference schedule
├── data/chat_sessions.sqlite       # Persistent agent conversation memory
├── tests/test_rag_service.py
├── .env                            # Placeholder config (gitignored)
├── .env.example                    # Environment template
├── .gitignore
├── requirements.txt                # Python dependencies
└── README.md
```

## Running Tests

```bash
pytest
```
