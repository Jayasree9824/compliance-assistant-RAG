"""
Retrieval layer: embeds a query and fetches the top-k most relevant chunks
from the vector store, filtering out anything below the similarity
threshold so weakly-related chunks don't get passed to the LLM as if they
were confident matches.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import settings
from src.embeddings.embedder import Embedder
from src.vectorstore.faiss_store import FaissStore, SearchResult


@dataclass
class RetrievedContext:
    results: list[SearchResult]

    @property
    def is_empty(self) -> bool:
        return len(self.results) == 0

    def to_prompt_block(self) -> str:
        """Render retrieved chunks as a numbered, citable context block."""
        lines = []
        for i, r in enumerate(self.results, start=1):
            lines.append(f"[{i}] Document: {r.doc_id} | {r.section_hint} | relevance={r.score:.2f}\n{r.text}")
        return "\n\n".join(lines)


class Retriever:
    def __init__(self, embedder: Embedder, store: FaissStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievedContext:
        top_k = top_k or settings.top_k
        query_vector = self.embedder.embed_query(query)
        raw_results = self.store.search(query_vector, top_k=top_k)
        filtered = [r for r in raw_results if r.score >= settings.similarity_threshold]
        return RetrievedContext(results=filtered)
