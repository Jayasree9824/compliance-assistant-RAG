"""
Centralized configuration for the RAG Compliance & Risk Assistant.

All tunable parameters live here so the rest of the codebase never hardcodes
paths, model names, or thresholds. Values can be overridden via environment
variables (see .env.example) which makes the project portable across local,
Docker, and cloud environments without touching code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Load .env file if python-dotenv is available (optional dependency).
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data" / "sample_policies"
    index_dir: Path = PROJECT_ROOT / "storage" / "faiss_index"

    # --- Chunking ---
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "75"))

    # --- Embeddings ---
    # Runs fully locally/offline via sentence-transformers - no API key needed.
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- Retrieval ---
    top_k: int = int(os.getenv("TOP_K", "4"))
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))

    # --- Generation (LLM) ---
    llm_provider: str = os.getenv("LLM_PROVIDER", "anthropic")  # "anthropic" | "openai" | "mock"
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    max_tokens: int = int(os.getenv("MAX_TOKENS", "800"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.1"))

    # --- Guardrails ---
    allowed_topics: tuple = field(
        default_factory=lambda: (
            "aml",
            "kyc",
            "anti-money laundering",
            "sanctions",
            "compliance",
            "risk",
            "model risk",
            "regulatory",
            "policy",
            "fintrac",
            "pep",
            "due diligence",
            "transaction monitoring",
        )
    )
    max_query_length: int = int(os.getenv("MAX_QUERY_LENGTH", "1000"))


settings = Settings()
