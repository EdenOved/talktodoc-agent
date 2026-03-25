# TalkToDoc Agent

An **agentic document intelligence system** that ingests real **TXT / PDF / DOCX** files, stores chunk embeddings in **PostgreSQL + pgvector**, retrieves and reranks relevant content using **OpenAI embeddings** and **Cohere Rerank**, routes requests through **tool-based agent logic** with retries and state, and can deliver results to **Slack** for team communication.

## Problem

Teams work with many unstructured documents such as:

- meeting notes
- kickoff and planning documents
- requirement documents
- internal writeups
- PDF / DOCX / TXT files

The information inside these files is usually hard to search, summarize, operationalize, and share. Important action items and decisions often remain buried inside documents.

## Solution

TalkToDoc Agent turns unstructured documents into a searchable and actionable knowledge layer.

The system can:

- ingest real files
- extract and clean text
- split documents into chunks
- generate embeddings
- store vectors in PostgreSQL with pgvector
- retrieve relevant chunks for a query
- rerank results with Cohere for better precision
- run an agent that selects tools and retries when results are weak
- summarize content
- extract action items
- compare documents
- send useful outputs to Slack

## Key Capabilities

- **File ingestion** for TXT, PDF, and DOCX
- **Vector search** with pgvector
- **Two-stage retrieval**:
  - stage 1: semantic retrieval with OpenAI embeddings
  - stage 2: precision reranking with Cohere
- **Agentic tool use**:
  - `search_documents`
  - `summarize_documents`
  - `extract_action_items`
  - `compare_documents`
- **Reasoning loop** with retry and query rewrite
- **Run traceability** with persisted runs and tool calls
- **Slack delivery** for team communication after successful runs

## Architecture Overview

### 1. Ingestion
The system accepts either:
- direct JSON content via `/ingest`
- real file uploads via `/ingest/file`

Supported file types:
- `.txt`
- `.pdf`
- `.docx`

### 2. Parsing
Each file type is parsed with the appropriate logic:
- TXT: UTF-8 decoding
- PDF: `pypdf`
- DOCX: `python-docx`

### 3. Chunking
Parsed text is split into chunks with overlap to preserve context.

### 4. Embeddings
Each chunk receives an embedding using OpenAI:
- `text-embedding-3-small`

If the external API fails, the system can fall back gracefully so the pipeline remains usable.

### 5. Storage
Chunks and metadata are stored in PostgreSQL.

Vector representations are stored in `pgvector`, enabling semantic similarity search.

### 6. Retrieval
For each query:
- a query embedding is generated
- candidate chunks are retrieved from pgvector
- search can optionally be scoped to a specific `document_id`

### 7. Reranking
Candidate chunks are reranked with Cohere:
- model: `rerank-v4.0-fast`

This improves precision by promoting the most relevant chunk before sending context into the agent or summary step.

### 8. Agent Layer
The agent receives:
- a user query
- an optional `document_id`

It then:
- selects the best tool
- executes it
- evaluates whether the result is weak
- retries once with a rewritten query when necessary
- returns the final result
- stores run metadata and tool traces

### 9. Delivery Layer
After a successful run, results can be sent to Slack through a dedicated endpoint.

Slack is intentionally implemented as a **post-run delivery action**, not as part of the internal reasoning loop. This keeps reasoning separate from external side effects and avoids noisy or premature messages.

## Tech Stack

### Backend
- Python
- FastAPI

### Database
- PostgreSQL
- pgvector
- SQLAlchemy

### Validation and Settings
- Pydantic
- pydantic-settings

### Document Parsing
- pypdf
- python-docx
- python-multipart

### AI / LLM / Retrieval
- OpenAI API
- Cohere Rerank
- LangChain

### Infrastructure
- Docker Compose

### Testing
- pytest

### Integrations
- Slack Incoming Webhook

## Models and AI Components

### OpenAI
- **Embeddings**: `text-embedding-3-small`
- **Agent / summary model**: `gpt-4.1-mini`

### Cohere
- **Rerank model**: `rerank-v4.0-fast`

## Database Schema

### `documents`
Stores high-level document metadata:
- `id`
- `filename`
- `title`
- `created_at`

### `document_chunks`
Stores chunked content and embeddings:
- `id`
- `document_id`
- `chunk_index`
- `content`
- `page_number`
- `metadata_json`
- `embedding`

### `agent_runs`
Stores agent execution metadata:
- `id`
- `query`
- `intent`
- `status`
- `result_json`
- `created_at`

### `tool_calls`
Stores tool-level traces:
- `id`
- `run_id`
- `tool_name`
- `input_json`
- `output_json`
- `status`
- `created_at`

## API Endpoints

### Health
- `GET /health`

### Ingestion
- `POST /ingest`
- `POST /ingest/file`

### Search
- `POST /search`

### Agent
- `POST /agent/run`

### Runs
- `GET /runs/{run_id}`

### Slack
- `POST /runs/{run_id}/send-to-slack`

## Agent Design

### Tool Selection
The agent uses tool-based orchestration. It can select and execute the appropriate tool for the user’s request.

### Tools
Current tools:
- `search_documents`
- `summarize_documents`
- `extract_action_items`
- `compare_documents`

### Reasoning Loop
The agent does not stop after a single attempt.

If the result is weak:
- it rewrites the query
- retries once
- then either returns a better answer or exits gracefully

### State
Each run stores execution state such as:
- attempt count
- retry history
- termination reason

### Traceability
Every run is persisted with:
- final result
- tool calls
- tool inputs and outputs

This makes the system easier to inspect, debug, and explain.

## Slack Integration

Slack is used as a **team communication channel**, not as a reasoning tool.

The system sends to Slack only after:
- a run is completed
- the result is useful
- an explicit post-run send action is triggered

This is useful for sharing:
- summaries
- action items
- document insights

## Why the Retrieval Stack Is Strong

The retrieval pipeline is intentionally split into two stages:

### Stage 1 — Semantic Recall
OpenAI embeddings + pgvector retrieve candidate chunks with semantic similarity.

### Stage 2 — Precision Reranking
Cohere reranks the candidates to improve precision and reduce noisy Top-K retrieval.

This helps prevent weak context selection and improves grounding quality for downstream answers.

## Testing

The project includes tests for:
- health endpoint
- ingestion
- file upload
- search
- agent behavior

Run tests with:

```bash
pytest
```

## Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/EdenOved/talktodoc-agent.git
cd talktodoc-agent
```

### 2. Create environment file

Create a `.env` file based on `.env.example`.

### 3. Install dependencies

```bash
pip install -e .
```

### 4. Start PostgreSQL

```bash
docker compose up -d
```

### 5. Run the API

```bash
uvicorn src.main:app --reload
```

## Environment Variables

Example variables:

```env
APP_NAME=TalkToDoc Agent
APP_ENV=development
APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO

DATABASE_URL=postgresql+psycopg://postgres:postgres@127.0.0.1:5432/talktodoc

OPENAI_API_KEY=your_openai_api_key_here
EMBEDDING_MODEL=text-embedding-3-small
AGENT_MODEL=gpt-4.1-mini

COHERE_API_KEY=your_cohere_api_key_here
COHERE_RERANK_MODEL=rerank-v4.0-fast
RERANK_ENABLED=true
VECTOR_TOP_K=10
FINAL_TOP_K=3

SLACK_WEBHOOK_URL=your_slack_webhook_url_here
SLACK_ENABLED=false
SLACK_DEFAULT_CHANNEL_NAME=document-agent-updates
```

## What Makes This Project Strong

This project demonstrates:

- practical RAG system design
- real document ingestion
- vector database integration
- reranking for retrieval quality
- tool-based agent orchestration
- retry and reasoning behavior
- persisted run traces
- external business communication through Slack
- production-minded backend thinking

## Current Status

Implemented and working:
- TXT / PDF / DOCX ingestion
- OpenAI embeddings
- PostgreSQL + pgvector storage
- scoped search by `document_id`
- Cohere reranking
- agent tool execution
- retry loop
- state and trace persistence
- Slack delivery

Potential future improvements:
- stronger document comparison logic
- richer metadata extraction
- UI layer
- auth and deployment

## How to Explain It in One Sentence

TalkToDoc Agent is an agentic RAG backend that ingests real documents, stores semantic vectors in PostgreSQL with pgvector, reranks retrieved candidates with Cohere, answers requests through tool-based agent logic with retries and state, and can deliver useful results to Slack for team communication.
