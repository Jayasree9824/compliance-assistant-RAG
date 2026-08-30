"""
Embedding generation.

Uses a local sentence-transformers model so the project runs fully offline
and free of API cost for the embedding step (only the generation step needs
an LLM API key). Swapping to an API-based embedding model (OpenAI, Cohere,
Voyage) only requires implementing the same `embed` interface below.
"""

from __future__ import annotations

import numpy as np


class Embedder:
    """Thin wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str):
        # Imported lazily so importing this module doesn't force a heavy
        # torch/sentence-transformers load until an Embedder is actually used
        # (keeps unit tests for other modules fast).
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a (len(texts), dimension) float32 array of L2-normalized embeddings."""
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so cosine similarity == dot product
            show_progress_bar=False,
        )
        return embeddings.astype("float32")

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed([text])[0]
