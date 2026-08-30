"""
Vector store backed by FAISS.

FAISS is used instead of a hosted vector DB so the whole project can be
cloned and run with zero external infrastructure. The public interface
(`build`, `search`, `save`, `load`) is intentionally small so a hosted store
(Pinecone, Weaviate, pgvector) could be substituted behind the same
interface in a production deployment.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SearchResult:
    chunk_id: str
    doc_id: str
    source_path: str
    section_hint: str
    text: str
    score: float  # cosine similarity, higher is more relevant


class FaissStore:
    def __init__(self, dimension: int):
        import faiss  # local import: keeps module import light for tests

        self.dimension = dimension
        # Inner product on normalized vectors == cosine similarity.
        self._index = faiss.IndexFlatIP(dimension)
        self._metadata: list[dict] = []

    def build(self, vectors: np.ndarray, metadata: list[dict]) -> None:
        if len(metadata) != vectors.shape[0]:
            raise ValueError("vectors and metadata must have the same length")
        self._index.add(vectors)
        self._metadata.extend(metadata)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        if self._index.ntotal == 0:
            return []
        query_vector = query_vector.reshape(1, -1)
        scores, indices = self._index.search(query_vector, min(top_k, self._index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            meta = self._metadata[idx]
            results.append(
                SearchResult(
                    chunk_id=meta["chunk_id"],
                    doc_id=meta["doc_id"],
                    source_path=meta["source_path"],
                    section_hint=meta["section_hint"],
                    text=meta["text"],
                    score=float(score),
                )
            )
        return results

    def save(self, directory: Path) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "index.faiss"))
        with open(directory / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)
        with open(directory / "manifest.json", "w") as f:
            json.dump({"dimension": self.dimension, "num_chunks": len(self._metadata)}, f, indent=2)

    @classmethod
    def load(cls, directory: Path) -> "FaissStore":
        import faiss

        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        store = cls(dimension=manifest["dimension"])
        store._index = faiss.read_index(str(directory / "index.faiss"))
        with open(directory / "metadata.pkl", "rb") as f:
            store._metadata = pickle.load(f)
        return store
