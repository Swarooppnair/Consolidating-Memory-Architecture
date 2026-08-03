# Consolidating Memory Architecture (CMA)

CMA is a locally-hosted memory architecture for LLM agents designed to manage long-term state across conversations. It combines fast episodic retrieval with structured semantic memory consolidation and a two-tier forgetting system.

## Architecture

CMA implements a dual-store memory layout. Incoming conversation turns are stored immediately in an episodic log indexed using hybrid vector search (FAISS) and lexical search (BM25) fused via Reciprocal Rank Fusion (RRF). An on-demand consolidation module pulls batches of episodic entries and uses a local LLM to extract durable, structured user facts into a SQLite database. During inference, relevant episodic turns and semantic facts are retrieved and formatted into the system prompt context. Forgetting is decoupled into soft deletion (runtime suppression) and hard deletion (offline model weight editing).

## Setup Instructions

### Prerequisites
- Python 3.10+
- Node.js 18+
- Ollama running at `http://localhost:11434`

### 1. Pull Required Models
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

### 2. Backend Setup
```bash
cd cma
pip install -r requirements.txt
uvicorn backend.main:app --reload
```
The FastAPI backend will start at `http://localhost:8000`.

### 3. Frontend Setup
```bash
cd cma/frontend
npm install
npm run dev
```
The React + Vite frontend will start at `http://localhost:3000`.

## Design Notes

### Two-Tier Forgetting Decision
Soft delete sets a suppression flag on episodic log entries or SQLite facts. Suppressed memories are excluded at query time by retrieval filters without losing raw logs. Hard delete uses ROME (Rank-One Model Editing) to directly alter transformer weight matrices in an offline step, targeting layer 17 `down_proj` weights to surgically erase or overwrite learned factual associations. This separation ensures runtime privacy and safety without requiring expensive live weight updates during user interactions.

### On-Demand Consolidation
Consolidation is triggered explicitly rather than running on a fixed schedule. Scheduled consolidation in local edge deployments introduces unpredictable compute spikes and risk of duplicate fact extraction when conversations are sparse. On-demand triggering allows the caller or interface to batch memory processing at clean conversational boundaries.
