"""
Chunking strategy.

Splits each document into overlapping, section-aware chunks before
embedding. Chunking quality has an outsized effect on RAG accuracy, so this
module implements two things most naive tutorials skip:

1. Splitting on natural section boundaries (numbered headings like "3.2")
   first, then falling back to sliding-window splitting only for sections
   that are still too long. This keeps citations meaningful ("Section 3.2")
   instead of arbitrary character offsets.
2. Overlap between adjacent chunks so an answer that spans a chunk boundary
   is not lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.ingestion.loader import RawDocument

# Matches numbered section headings like "3." or "3.2" at the start of a line.
_SECTION_HEADING_RE = re.compile(r"(?m)^(?=\d+(\.\d+)?\s)")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    section_hint: str
    text: str


def _split_into_sections(text: str) -> list[str]:
    parts = _SECTION_HEADING_RE.split(text)
    # re.split with a lookahead group can interleave None/group captures;
    # filter to keep only non-empty text segments.
    sections = [p for p in parts if p and p.strip()]
    return sections if sections else [text]


def _sliding_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def _extract_section_hint(section_text: str) -> str:
    match = re.match(r"^(\d+(?:\.\d+)?)", section_text.strip())
    return f"Section {match.group(1)}" if match else "General"


def chunk_document(doc: RawDocument, chunk_size: int, overlap: int) -> list[Chunk]:
    """Chunk a single RawDocument, preserving a human-readable section hint."""
    chunks: list[Chunk] = []
    counter = 0

    for section in _split_into_sections(doc.text):
        section_hint = _extract_section_hint(section)
        for piece in _sliding_window(section.strip(), chunk_size, overlap):
            counter += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::chunk_{counter}",
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    section_hint=section_hint,
                    text=piece,
                )
            )
    return chunks


def chunk_documents(docs: list[RawDocument], chunk_size: int, overlap: int) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, chunk_size, overlap))
    return all_chunks
