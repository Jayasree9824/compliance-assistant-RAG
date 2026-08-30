"""
FastAPI service exposing the compliance RAG pipeline as a REST API.

Run locally:
    uvicorn src.api.main:app --reload --port 8000

Then:
    curl -X POST http://localhost:8000/query \
         -H "Content-Type: application/json" \
         -d '{"question": "How often must High risk customers be reviewed?"}'

Interactive docs are auto-generated at http://localhost:8000/docs
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag.pipeline import CompliancePipeline

app = FastAPI(
    title="RAG Compliance & Risk Assistant",
    description=(
        "Retrieval-augmented Q&A over AML/KYC/compliance policy documents, "
        "with citation grounding and AML-aware guardrails."
    ),
    version="0.1.0",
)


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["How often must High risk customers be reviewed under the KYC policy?"],
    )


class Citation(BaseModel):
    document: str
    section: str
    relevance_score: float
    source_path: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    blocked: bool
    block_reason: str | None = None
    warnings: list[str] | None = None


@lru_cache(maxsize=1)
def get_pipeline() -> CompliancePipeline:
    # Cached so the embedding model and FAISS index are loaded once per
    # process, not on every request.
    return CompliancePipeline.from_index()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Index not found - run `python scripts/build_index.py` first. ({exc})",
        )

    result = pipeline.answer(request.question)
    return QueryResponse(
        answer=result.answer,
        citations=result.citations,
        blocked=result.blocked,
        block_reason=result.block_reason,
        warnings=result.warnings,
    )
