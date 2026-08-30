# 🛡️ RAG Compliance & Risk Assistant

A production-style **Retrieval-Augmented Generation (RAG)** system that answers questions over
AML / KYC / Model Risk policy documents — with **citation grounding** and **AML-aware
guardrails**. Built to mirror the kind of GenAI-for-compliance systems used by banks (fraud
investigation copilots, regulatory Q&A tools, policy assistants).

> ⚠️ **Disclaimer:** The policy documents in `data/sample_policies/` are original, fictional
> sample documents written for this project. They are **not** real regulatory text from
> FINTRAC, OSFI, or any institution, and this project is **not** a compliance tool intended
> for production use as-is.

[![CI](https://github.com/Jayasree9824/rag-compliance-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Jayasree9824/rag-compliance-assistant/actions)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Table of Contents

1. [Why this project](#why-this-project)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [How it works — step by step](#how-it-works--step-by-step)
5. [Quickstart](#quickstart)
6. [Configuration](#configuration)
7. [Running with Docker](#running-with-docker)
8. [Testing](#testing)
9. [Guardrails in detail](#guardrails-in-detail)
10. [Extending the project](#extending-the-project)
11. [Roadmap](#roadmap)

---

## Why this project

Financial institutions are increasingly deploying LLMs to help investigators and analysts
navigate dense regulatory policy (AML, KYC, sanctions, model risk) — but an LLM that answers
from its own training data is a liability in a regulated environment: it can hallucinate a
threshold, cite a rule that doesn't exist, or worse, coach a "tipping off" violation.

This project demonstrates the pattern banks actually need:

- **Retrieval over the institution's own policy documents**, not the model's parametric memory
- **Mandatory citation grounding** — every claim is traceable to a specific document and section
- **Guardrails on both sides of the LLM call** — input scoping/injection defense, and output
  groundedness/compliance checks
- **A pluggable, provider-agnostic architecture** — swap embeddings, vector store, or LLM
  provider without touching the rest of the system

---

## Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Input Guardrails]
    B -- blocked --> Z1[Return refusal - no LLM call made]
    B -- allowed --> C[Embed Query<br/>sentence-transformers]
    C --> D[FAISS Vector Search<br/>top-k similarity]
    D --> E{Relevant chunks<br/>found?}
    E -- no --> F[Generator forced to<br/>refuse - no context]
    E -- yes --> G[Build cited context block]
    G --> H[LLM Generation<br/>Anthropic / OpenAI / Mock]
    F --> H
    H --> I[Output Guardrails<br/>citation check + tipping-off check]
    I -- blocked --> Z2[Return safe fallback answer]
    I -- allowed --> J[Return grounded answer<br/>+ citations]

    subgraph Offline Ingestion Pipeline
      K[Policy Documents<br/>.txt / .pdf] --> L[Load]
      L --> M[Chunk by section<br/>+ sliding window overlap]
      M --> N[Embed chunks]
      N --> O[Build & persist<br/>FAISS index]
    end

    O -.-> D
```

**Two pipelines:**
1. **Offline ingestion** (`scripts/build_index.py`) — run once, or whenever policy documents
   change. Loads documents → chunks them → embeds them → persists a FAISS index to disk.
2. **Online query** (FastAPI `/query` endpoint or Streamlit app) — loads the persisted index
   once at startup, then serves each question through guardrails → retrieval → generation →
   guardrails.

---

## Project structure

```
rag-compliance-assistant/
├── data/sample_policies/       # Source policy documents (AML, KYC, Model Risk)
├── src/
│   ├── config.py                # Central, env-driven configuration
│   ├── ingestion/
│   │   ├── loader.py             # Reads .txt/.pdf files into RawDocument objects
│   │   └── chunker.py            # Section-aware chunking with overlap
│   ├── embeddings/
│   │   └── embedder.py           # sentence-transformers wrapper
│   ├── vectorstore/
│   │   └── faiss_store.py        # FAISS index build/search/save/load
│   ├── rag/
│   │   ├── retriever.py          # Query embedding + similarity search + filtering
│   │   ├── generator.py          # Pluggable LLM providers (Anthropic/OpenAI/Mock)
│   │   └── pipeline.py           # Orchestrates guardrails + retrieval + generation
│   ├── guardrails/
│   │   ├── input_guard.py        # Topic scoping, injection defense, length/PII checks
│   │   └── output_guard.py       # Citation/groundedness check, tipping-off check
│   └── api/
│       └── main.py               # FastAPI REST service
├── app/
│   └── streamlit_app.py          # Interactive demo UI
├── scripts/
│   └── build_index.py            # CLI: build the FAISS index from source docs
├── tests/                        # Unit tests (pytest)
├── .github/workflows/ci.yml      # Lint + test + smoke-test on every push/PR
├── Dockerfile / docker-compose.yml
├── requirements.txt / pyproject.toml / Makefile
└── .env.example
```

---

## How it works — step by step

### 1. Ingestion (`src/ingestion/loader.py`)
Every `.txt`, `.md`, or `.pdf` file in `data/sample_policies/` is read into a `RawDocument`
(`doc_id`, `source_path`, `text`). New formats are added by registering one function in a
dictionary — nothing else in the pipeline needs to change.

### 2. Chunking (`src/ingestion/chunker.py`)
Naively splitting text every N characters destroys context and produces meaningless
citations ("chunk 14 of 37"). Instead:
- Text is first split on **numbered section headings** (e.g. `3.2 Transaction Monitoring`),
  so a citation reads `[Source: aml_policy, Section 3.2]` instead of an arbitrary offset.
- Any section still longer than `CHUNK_SIZE` words is further split with a **sliding window**
  (default 500 words, 75-word overlap), so an answer that spans a boundary isn't lost.

### 3. Embedding (`src/embeddings/embedder.py`)
Chunks are embedded locally using `sentence-transformers/all-MiniLM-L6-v2` — free, offline,
no API key required. Embeddings are L2-normalized so cosine similarity reduces to a dot
product, which FAISS's `IndexFlatIP` computes directly.

### 4. Indexing (`src/vectorstore/faiss_store.py`)
Vectors + metadata (`doc_id`, `section_hint`, `text`, `source_path`) are stored in a FAISS
flat index and persisted to disk (`storage/faiss_index/`) as three files: the FAISS index
itself, a pickled metadata list, and a small JSON manifest. This whole step is run once via:
```bash
python scripts/build_index.py
```

### 5. Input guardrails (`src/guardrails/input_guard.py`)
Before a query ever reaches the retriever or LLM:
- **Length check** — rejects abnormally long input.
- **Topic scoping** — the assistant only answers AML/KYC/compliance/model-risk questions.
  An off-topic question ("what's the weather?") is refused with zero LLM calls made.
- **Prompt-injection heuristics** — flags "ignore previous instructions" style patterns.
- **PII pattern detection** — warns (doesn't block) if the query itself looks like it
  contains an email, SIN, or card number.

### 6. Retrieval (`src/rag/retriever.py`)
The query is embedded with the same model used for indexing, FAISS returns the top-k most
similar chunks, and any result below `SIMILARITY_THRESHOLD` is dropped — so a weakly related
chunk is never presented to the LLM as if it were a confident match.

### 7. Generation (`src/rag/generator.py`)
The retrieved chunks are rendered into a numbered, citable context block and passed to the
LLM with a system prompt that requires: (a) answers grounded only in the provided context,
(b) an explicit `[Source: document, section]` citation after every claim, (c) an explicit
refusal sentence when context is insufficient, and (d) a hard rule against "tipping off"
language. Three interchangeable providers are implemented — **Anthropic**, **OpenAI**, and a
dependency-free **Mock** generator so the whole pipeline can be demoed and tested with zero
API keys.

### 8. Output guardrails (`src/guardrails/output_guard.py`)
After generation, before the user sees anything:
- **Groundedness/citation check** — if context was retrieved but the answer contains no
  `[Source: ...]` marker, the answer is rejected and replaced with a safe fallback. This is
  the core anti-hallucination control.
- **Tipping-off check** — regex-based detection of language that would coach disclosing an
  investigation or STR filing to a customer, which is illegal under AML regulation.

### 9. Serving
Both the **FastAPI** service (`src/api/main.py`, `/query` endpoint, auto-generated docs at
`/docs`) and the **Streamlit** demo (`app/streamlit_app.py`) call the exact same
`CompliancePipeline.answer()` method, so behavior can never drift between the two front ends.

---

## Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/Jayasree9824/rag-compliance-assistant.git
cd rag-compliance-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure (the default LLM_PROVIDER=mock needs no API key at all)
cp .env.example .env

# 3. Build the vector index from the sample policy documents
python scripts/build_index.py

# 4. Run it — pick one:
uvicorn src.api.main:app --reload --port 8000     # REST API + Swagger docs at /docs
# or
streamlit run app/streamlit_app.py                # interactive demo UI
```

To use a real LLM instead of the offline mock generator, edit `.env`:
```bash
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

**Example API call:**
```bash
curl -X POST http://localhost:8000/query \
     -H "Content-Type: application/json" \
     -d '{"question": "How often must High risk customers be reviewed?"}'
```

**Example response:**
```json
{
  "answer": "High risk customers must be reviewed every 6 months [Source: kyc_policy, Section 3.1]...",
  "citations": [
    {"document": "kyc_policy", "section": "Section 3.1", "relevance_score": 0.81, "source_path": "..."}
  ],
  "blocked": false,
  "block_reason": null,
  "warnings": null
}
```

---

## Configuration

All settings live in `src/config.py` and can be overridden via environment variables
(see `.env.example` for the full list): `LLM_PROVIDER`, `ANTHROPIC_MODEL`, `OPENAI_MODEL`,
`CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD`, `EMBEDDING_MODEL`,
`MAX_QUERY_LENGTH`, `TEMPERATURE`, `MAX_TOKENS`.

---

## Running with Docker

```bash
docker build -t rag-compliance-assistant .
docker run -p 8000:8000 --env-file .env rag-compliance-assistant
```

Or with docker-compose (reads `LLM_PROVIDER`/API keys from your shell environment or `.env`):
```bash
docker-compose up --build
```

The image builds the FAISS index at build time using the bundled sample documents, so the
container is ready to serve immediately.

---

## Testing

```bash
pytest -v
```

17 unit tests cover chunking (section-boundary splitting, sliding-window overlap), document
loading, and both guardrail layers (topic scoping, injection defense, PII detection,
citation/groundedness enforcement, tipping-off detection). CI (`.github/workflows/ci.yml`)
runs linting (`ruff`), formatting checks (`black`), the full test suite, and an end-to-end
smoke test using the Mock generator on every push and pull request — so the pipeline's
correctness is verified without needing a paid API key in CI.

---

## Guardrails in detail

| Layer | Check | Behavior |
|---|---|---|
| Input | Topic scoping | Refuses questions unrelated to AML/KYC/compliance/model risk |
| Input | Prompt injection | Blocks "ignore previous instructions" style patterns |
| Input | Length limit | Rejects abnormally long queries |
| Input | PII pattern detection | Warns (non-blocking) on emails/SIN/card-number-like patterns |
| Output | Groundedness / citation | Rejects answers with claims but no `[Source: ...]` citation |
| Output | Tipping-off detection | Blocks language coaching disclosure of an STR/investigation |

This mirrors the control set described in the sample `model_risk_policy.txt` included in
this repo (Section 3: "Generative AI and Large Language Model Controls") — the project is
effectively implementing its own sample policy's requirements.

---

## Extending the project

- **New document format** (`.docx`, `.html`): add one loader function in `loader.py`.
- **New LLM provider** (Gemini, Cohere, local model): implement `BaseGenerator` in
  `generator.py`.
- **Hosted vector DB** (Pinecone, Weaviate, pgvector): implement the same
  `build/search/save/load` interface as `FaissStore`.
- **Real regulatory documents**: drop them into `data/sample_policies/` (or point
  `DATA_DIR` elsewhere) and re-run `python scripts/build_index.py`.

## Roadmap

- [ ] Add an LLM-as-judge evaluation harness (hallucination rate, groundedness score)
- [ ] Add conversation memory / multi-turn follow-up questions
- [ ] Add a re-ranking step (cross-encoder) after initial FAISS retrieval
- [ ] Add role-based access control for different policy document sets

---

## License

MIT — see [LICENSE](LICENSE).
