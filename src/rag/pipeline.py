"""
The end-to-end RAG pipeline: input guardrails -> retrieval -> generation ->
output guardrails. This is the single entry point used by both the FastAPI
service and the Streamlit UI, so the two front ends can never drift apart in
behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.config import settings
from src.embeddings.embedder import Embedder
from src.guardrails.input_guard import check_input
from src.guardrails.output_guard import check_output
from src.rag.generator import BaseGenerator, get_generator
from src.rag.retriever import Retriever
from src.vectorstore.faiss_store import FaissStore


@dataclass
class PipelineResponse:
    answer: str
    citations: list[dict] = field(default_factory=list)
    blocked: bool = False
    block_reason: str | None = None
    warnings: list[str] | None = None


class CompliancePipeline:
    def __init__(self, retriever: Retriever, generator: BaseGenerator):
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def from_index(cls, index_dir=None) -> "CompliancePipeline":
        index_dir = index_dir or settings.index_dir
        embedder = Embedder(settings.embedding_model_name)
        store = FaissStore.load(index_dir)
        retriever = Retriever(embedder=embedder, store=store)
        generator = get_generator()
        return cls(retriever=retriever, generator=generator)

    def answer(self, query: str) -> PipelineResponse:
        # 1. Input guardrails - reject before spending a single embedding/LLM call.
        input_check = check_input(query)
        if not input_check.allowed:
            return PipelineResponse(answer=input_check.reason, blocked=True, block_reason=input_check.reason)

        # 2. Retrieval.
        context = self.retriever.retrieve(query)

        # 3. Generation.
        raw_answer = self.generator.generate(query, context)

        # 4. Output guardrails.
        output_check = check_output(raw_answer, has_context=not context.is_empty)
        if not output_check.allowed:
            return PipelineResponse(
                answer=output_check.revised_answer,
                blocked=True,
                block_reason=output_check.reason,
                warnings=input_check.warnings,
            )

        citations = [
            {
                "document": r.doc_id,
                "section": r.section_hint,
                "relevance_score": round(r.score, 3),
                "source_path": r.source_path,
            }
            for r in context.results
        ]
        return PipelineResponse(answer=raw_answer, citations=citations, warnings=input_check.warnings)
