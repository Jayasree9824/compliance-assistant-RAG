"""
CLI script: ingest -> chunk -> embed -> build FAISS index -> save to disk.

Run this once (or whenever the source policy documents change):

    python scripts/build_index.py

It reads every .txt/.md/.pdf file in `data/sample_policies/` (configurable
via `--data-dir`) and writes a persisted FAISS index to `storage/faiss_index/`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import settings
from src.embeddings.embedder import Embedder
from src.ingestion.chunker import chunk_documents
from src.ingestion.loader import load_documents
from src.vectorstore.faiss_store import FaissStore


def main():
    parser = argparse.ArgumentParser(description="Build the compliance-assistant FAISS index.")
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--index-dir", type=Path, default=settings.index_dir)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    args = parser.parse_args()

    t0 = time.time()

    print(f"[1/4] Loading documents from {args.data_dir} ...")
    docs = list(load_documents(args.data_dir))
    if not docs:
        raise SystemExit(f"No supported documents found in {args.data_dir}")
    print(f"      Loaded {len(docs)} document(s): {[d.doc_id for d in docs]}")

    print(f"[2/4] Chunking (chunk_size={args.chunk_size}, overlap={args.chunk_overlap}) ...")
    chunks = chunk_documents(docs, chunk_size=args.chunk_size, overlap=args.chunk_overlap)
    print(f"      Produced {len(chunks)} chunks.")

    print(f"[3/4] Embedding chunks with '{settings.embedding_model_name}' ...")
    embedder = Embedder(settings.embedding_model_name)
    vectors = embedder.embed([c.text for c in chunks])

    print(f"[4/4] Building FAISS index and saving to {args.index_dir} ...")
    store = FaissStore(dimension=embedder.dimension)
    metadata = [
        {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "source_path": c.source_path,
            "section_hint": c.section_hint,
            "text": c.text,
        }
        for c in chunks
    ]
    store.build(vectors, metadata)
    store.save(args.index_dir)

    print(f"Done in {time.time() - t0:.1f}s. Index saved to: {args.index_dir}")


if __name__ == "__main__":
    main()
